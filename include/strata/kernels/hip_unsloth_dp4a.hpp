// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/kernels/hip_unsloth_dp4a.hpp - Clean-room AMD Wave32 DP4A & fused EXP_MODE=8
// primitives and launchers for RDNA2 (gfx1030..1036, incl. Steam Deck gfx1033), RDNA3/3.5
// (gfx1100..1151), and RDNA4 (gfx1200/1201).
//
// Covers all primary Unsloth GGUF quants:
//   Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8), IQ4_XS (23), IQ3_XXS (18), NVFP4 (40).
#pragma once

#include "strata/kernels/native_mmvq.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#endif

namespace strata::kernels::hip_unsloth {

inline bool gcn_is(const char* gcn, const char* name) noexcept {
    if (gcn == nullptr) return false;
    const std::size_t n = std::strlen(name);
    return std::strncmp(gcn, name, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

inline bool gcn_is_rdna2_plus(const char* gcn) noexcept {
    return gcn_is(gcn, "gfx1030") || gcn_is(gcn, "gfx1031") || gcn_is(gcn, "gfx1032") ||
           gcn_is(gcn, "gfx1033") || gcn_is(gcn, "gfx1034") || gcn_is(gcn, "gfx1035") ||
           gcn_is(gcn, "gfx1036") || gcn_is(gcn, "gfx1100") || gcn_is(gcn, "gfx1101") ||
           gcn_is(gcn, "gfx1102") || gcn_is(gcn, "gfx1103") || gcn_is(gcn, "gfx1150") ||
           gcn_is(gcn, "gfx1151") || gcn_is(gcn, "gfx1200") || gcn_is(gcn, "gfx1201");
}

/// Minimal self-contained layout descriptor matching Strata's NativeExpertLayout binary layout.
struct HipExpertLayout {
    int gu_type = -1;
    int d_type = -1;
    int64_t n_embd = 0;
    int64_t n_ff = 0;
    std::size_t gu_row = 0;
    std::size_t d_row = 0;
    std::size_t up_off = 0;
    std::size_t down_off = 0;
    std::size_t bytes = 0;
    std::size_t tail_off = 0;  // NVFP4: {s_gate, s_up, s_down, 0} at blob + tail_off; 0 = none
    int had_block = 0;         // >0 means Hadamard-folded down weights; fused EXP_MODE=8 MUST decline
};

/// Bytes of one row of `n` elements for supported Unsloth quant types (0 if unsupported/misaligned).
inline std::size_t hip_quant_row_bytes(int ggml_type, int64_t n) noexcept {
    switch (ggml_type) {
        case 2:  return (n % 32 == 0)  ? std::size_t(n / 32)  * 18u  : 0u;  // Q4_0
        case 7:  return (n % 32 == 0)  ? std::size_t(n / 32)  * 24u  : 0u;  // Q5_1
        case 8:  return (n % 32 == 0)  ? std::size_t(n / 32)  * 34u  : 0u;  // Q8_0
        case 10: return (n % 256 == 0) ? std::size_t(n / 256) * 84u  : 0u;  // Q2_K
        case 11: return (n % 256 == 0) ? std::size_t(n / 256) * 110u : 0u;  // Q3_K
        case 12: return (n % 256 == 0) ? std::size_t(n / 256) * 144u : 0u;  // Q4_K
        case 13: return (n % 256 == 0) ? std::size_t(n / 256) * 176u : 0u;  // Q5_K
        case 14: return (n % 256 == 0) ? std::size_t(n / 256) * 210u : 0u;  // Q6_K
        case 18: return (n % 256 == 0) ? std::size_t(n / 256) * 98u  : 0u;  // IQ3_XXS
        case 20: return (n % 32 == 0)  ? std::size_t(n / 32)  * 18u  : 0u;  // IQ4_NL
        case 21: return (n % 256 == 0) ? std::size_t(n / 256) * 110u : 0u;  // IQ3_S
        case 22: return (n % 256 == 0) ? std::size_t(n / 256) * 82u  : 0u;  // IQ2_S
        case 23: return (n % 256 == 0) ? std::size_t(n / 256) * 136u : 0u;  // IQ4_XS
        case 40: return (n % 64 == 0)  ? std::size_t(n / 64)  * 36u  : 0u;  // NVFP4
        case 42: return (n % 64 == 0)  ? std::size_t(n / 64)  * 18u  : 0u;  // Q2_0
        default: return 0u;
    }
}

#if defined(__HIPCC__)

__device__ __forceinline__ void hip_lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ int hip_dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
       defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)) && \
      __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const int sa = static_cast<int8_t>((ua >> (lane * 8)) & 0xffu);
        const int sb = static_cast<int8_t>((ub >> (lane * 8)) & 0xffu);
        sum += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int>(sum);
#endif
}

__device__ __forceinline__ int hip_ld_b2(const void* ptr, int i32) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    int v;
    __builtin_memcpy(&v, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(int));
    return v;
#else
    const uint16_t* p = static_cast<const uint16_t*>(ptr);
    return static_cast<int>(static_cast<uint32_t>(p[2 * i32]) |
                            (static_cast<uint32_t>(p[2 * i32 + 1]) << 16));
#endif
}

__device__ __forceinline__ int hip_ld_b4(const void* ptr, int i32) {
    return static_cast<const int*>(ptr)[i32];
}

// Wave32 DPP butterfly sum (5 instructions on RDNA2/3/4, zero LDS traffic).
__device__ __forceinline__ float hip_wsum32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
#endif
}

// Sub-warp 16-lane DPP butterfly sum (4 instructions on RDNA2/3/4, zero LDS traffic).
__device__ __forceinline__ float hip_wsum16(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 16);
    return v;
#endif
}

__device__ __forceinline__ float hip_wmax32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1033__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
#endif
}

// 6-instruction v_perm_b32 16-entry LUT lookup for 8 packed nibbles in `q4` (even nibbles -> .x, odd -> .y).
__device__ __forceinline__ int2 hip_vperm_lut16(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t q_even = q4;
    const uint32_t q_odd = q4 >> 4;
    const uint32_t sel_e = q_even & 0x07070707u;
    const uint32_t sel_o = q_odd & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, sel_e);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, sel_o);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, sel_e);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, sel_o);
    const uint32_t vx = __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1));
    const uint32_t vy = __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1));
    return make_int2(static_cast<int>(vx), static_cast<int>(vy));
}

// IQ4_NL / IQ4_XS codebook: {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
__device__ __forceinline__ int2 hip_iq4_lut16(uint32_t q4) {
    return hip_vperm_lut16(q4, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
}

// NVFP4 doubled E2M1 codebook: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
__device__ __forceinline__ int2 hip_fp4_lut16(uint32_t q4) {
    return hip_vperm_lut16(q4, 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
}

// 3-instruction sign expansion & bytewise two's complement for IQ3_XXS / IQ3_S / IQ2_S.
__device__ __forceinline__ int hip_iq_sign_negate(uint32_t grid, uint32_t s4) {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((grid ^ (t * 0xFFu)) + t);
}

// 2-instruction bytewise (x - 32) for Q6_K codes in [0..63].
__device__ __forceinline__ int hip_sub32_bytes(uint32_t x) {
    return static_cast<int>((x + 0x60606060u) ^ 0x80808080u);
}

// Exact UE4M3 / 2 -> FP32 decoder for NVFP4.
__device__ __forceinline__ float hip_ue4m3_to_f32_half(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    return exp == 0u ? static_cast<float>(man) * 0.0009765625f
                     : __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

__device__ __forceinline__ float hip_q8_1_finite(float v) {
    constexpr float kHMax = 65504.0f;
    return fabsf(v) > kHMax ? copysignf(kHMax, v) : v;
}

__device__ __forceinline__ int8_t hip_q8_1_quant(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return static_cast<int8_t>(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ __half2 hip_q8_1_ds(float d, float sum) {
    return __halves2half2(__float2half(hip_q8_1_finite(d)), __float2half(hip_q8_1_finite(sum)));
}

#endif  // defined(__HIPCC__)

/// Runtime enable check: true on RDNA2/3/4 Wave32 (including Steam Deck gfx1033) unless STRATA_HIP_DP4A=0.
bool hip_dp4a_enabled();

/// Wave32 DP4A multi-column decode GEMV for Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8),
/// IQ4_XS (23), IQ3_XXS (18), NVFP4 (40).
bool hip_unsloth_dp4a_mmvq(int ggml_type, const void* W_quant, const void* X_q8_1, float* Y,
                           int n_in, int n_out, int ncols, float global_scale, void* stream);

/// Wave32 DP4A batched slots / indirect-ids / grouped decode GEMV for strata-poly cached experts.
bool hip_unsloth_dp4a_slots(int ggml_type, const MmvqSlots& slots, int count, int n_in, int n_out, void* stream);
bool hip_unsloth_dp4a_ids(int ggml_type, const MmvqIds& ids, int count, int n_in, int n_out, void* stream);
bool hip_unsloth_dp4a_slots_grouped(int ggml_type, const MmvqSlotsGrouped& grp, int n_in, int n_out, void* stream);
bool hip_unsloth_dp4a_ids_grouped(int ggml_type, const MmvqIdsGrouped& grp, int max_groups, int n_in, int n_out, void* stream);

/// Fused EXP_MODE=8 gate + up + SwiGLU + q8_1 quantization in one launch (strata QFN on RDNA2/3/4).
bool hip_unsloth_exp8_gu_fused(const HipExpertLayout& L, const unsigned long long* grp_ptr,
                               const int32_t* grp_start, const int32_t* n_groups,
                               const int32_t* ent_tok, int64_t cap_groups,
                               const void* x_q8_1, void* h_q8_1, void* stream);

/// LDS-staged down projection for all 7 Unsloth quant types (8-lane sub-warp path for n_ff=512/640).
bool hip_unsloth_down_lds(const HipExpertLayout& L, const unsigned long long* grp_ptr,
                          const int32_t* grp_start, const int32_t* n_groups,
                          const int32_t* ent_dst, int64_t cap_groups,
                          const void* h_q8_1, float* out, void* stream);

}  // namespace strata::kernels::hip_unsloth
