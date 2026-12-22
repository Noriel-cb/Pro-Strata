// src/prefill/moe_fused_iq.cu - see include/strata/prefill/moe_fused_iq.hpp (#136: the native packs' prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/emulate.hpp"

#if defined(__HIPCC__)
#include "moe_f16_common.cuh"
#include "moe_f16_kq.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::prefill::fused {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill fused experts (native): %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww) { return ww == 1 ? 128 : 256 / ww; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
__host__ __device__ constexpr int kernel_threads(int ww) { return ww == 1 ? 256 : THREADS; }
__host__ __device__ constexpr int kernel_min_blocks(int ww) { return ww == 1 ? 2 : 1; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
// Turing: 2 (its copies are plain loads, so depth buys nothing, and 4 does not fit its 64 KB of shared memory)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int ASTAGES_DEV = 2;
constexpr bool T75_DEV = true;    // the Q2_0 stage epilogue in native_kernel: fewer instructions, its sums in another order
#else
constexpr int ASTAGES_DEV = ASTAGES;
constexpr bool T75_DEV = false;
#endif
__host__ __device__ constexpr int kernel_astages(int ww, int base_astages) {
    return (ww == 1 && base_astages > 3) ? 3 : base_astages;
}
constexpr int GU_ROWS_K = 2560, D_ROWS_K = 640;   // K of gate/up (n_embd) and of down (n_ff)

// the formats (ggml type ids)
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS, T_IQ2_XS = GGML_TYPE_IQ2_XS, T_IQ2_S = GGML_TYPE_IQ2_S,
              T_IQ3_XXS = GGML_TYPE_IQ3_XXS, T_IQ3_S = GGML_TYPE_IQ3_S, T_IQ4_XS = GGML_TYPE_IQ4_XS,
              T_IQ4_NL = GGML_TYPE_IQ4_NL, T_Q2_0 = GGML_TYPE_Q2_0,
              // Aurora (opt-in, HIP gfx11 only): Unsloth UD-Q4_K_XL's experts - gate/up Q4_K (one layer Q5_K), down Q5_1
              // (five layers Q8_0).  Their weights are w = d_w q + m_w (a minimum), so a sub-block's dot is
              //   sum w x = d_x (d_w sum q a + m_w sum a):
              // the activation blocks carry sum a per 32 values in their eight spare bytes (quant_act_nat_kernel and
              // the H epilogue write it for every path; no other format reads it)
              T_Q4_K = GGML_TYPE_Q4_K, T_Q5_K = GGML_TYPE_Q5_K, T_Q6_K = GGML_TYPE_Q6_K,
              T_Q5_1 = GGML_TYPE_Q5_1, T_Q8_0 = GGML_TYPE_Q8_0;
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_q2_0) == 18 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210 && sizeof(block_q5_1) == 24 &&
              sizeof(block_q8_0) == 34,
              "the block layouts this file decodes");

// block bytes, scale per 16 values, codebook bytes in shared memory
__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q6_K ? 210
         : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34 : 18;
}
// block element-count class: 256-value super-blocks vs 32-value blocks vs 64-value Q2_0
__host__ __device__ constexpr bool is_blk256(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S ||
           t == T_IQ4_XS || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K;
}
__host__ __device__ constexpr bool is_blk32(int t) {
    return t == T_IQ4_NL || t == T_Q5_1 || t == T_Q8_0;
}
// the formats with a minimum (w = d q + m), and the raw words a sub-block's load stage holds
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1; }
__host__ __device__ constexpr int raw_words(int t) {
    return t == T_Q4_K ? 10 : (t == T_Q5_K || t == T_Q6_K) ? 18 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9 : 5;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S || t == T_Q6_K; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : 0;
}
__host__ __device__ constexpr int sign_entries(int t) {
    return (t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ3_XXS) ? 128 : (t == T_IQ2_S || t == T_IQ3_S) ? 256 : 0;
}
__host__ __device__ constexpr int ws_floats_per_row(int t) { return (per16(t) || has_min(t)) ? 4 : 2; }
__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int astages = ASTAGES) {
    return (size_t) 2 * weight_rows(ww) * (WLD + ws_floats_per_row(t) * 4) +
           (size_t) kernel_astages(ww, astages) * tile_rows(ww) * AB +
           (size_t) tile_rows(ww) * 4 + grid_bytes(t) + (size_t) sign_entries(t) * sizeof(uint2);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// ---- activations in natural order: one warp per 64 values
__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    uint8_t* out = xa + w * AB;
    const int c0 = a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0, c1 = a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0;
    out[lane] = (uint8_t) (int8_t) c0;
    out[32 + lane] = (uint8_t) (int8_t) c1;
    int s0 = c0, s1 = c1;   // the codes' sums per 32 values (the formats with a minimum read them)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, o);
        s1 += __shfl_xor_sync(0xffffffffu, s1, o);
    }
    if (lane == 0) *(float4*) (out + 64) = make_float4(a0 / 127.0f, a1 / 127.0f, (float) s0, (float) s1);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// d = MAGIC + A (16 x 32 s8, row) * B (32 x 8 s8, col): the int32 dot with the magic bias already added (the C
// operand), so as_float(d) - 1.5 * 2^23 is the dot as a float
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
// the same at m16n8k16 (A 16 x 16, B 16 x 8)
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// four 8 x 16-byte matrices, row addresses from lanes 0-7, 8-15, 16-23, 24-31: lane (g, t) gets bytes 4t..4t+3 of row g
// of each - an mma fragment
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Turing (STRATA_PF_FUSED_SM75): plain copies instead of cp.async (the same bytes; the barriers around them stay), and
// the s8 MMAs as m8n8k16 - m16n8k32 is four (rows g / g + 8 by k 0-15 / 16-31), m16n8k16 two (rows g / g + 8), each
// pair starting from MAGIC.  The int32 sums are exact in any order: the same d as the sm_80 instructions.
__device__ __forceinline__ void cp16(void* dst, const void* src) { *(uint4*) dst = __ldg((const uint4*) src); }
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void mma8_s8(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma8_s8_c(int& d0, int& d1, uint32_t a, uint32_t b, int c) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c));
}
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8_c(d[0], d[1], a[0], b0, MAGIC);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8_c(d[2], d[3], a[1], b0, MAGIC);
    mma8_s8(d[2], d[3], a[3], b1);
}
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    mma8_s8_c(d[0], d[1], a0, b0, MAGIC);
    mma8_s8_c(d[2], d[3], a1, b0, MAGIC);
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
#endif
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750) || defined(__HIPCC__)
#if defined(__HIPCC__)
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
#endif
// ---- the load stage: a 32-value sub-block's bytes into registers, then int8 and scales
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity (bit 7 of v may be anything)
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
    v &= 0xFF;
    const uint32_t p = __popc(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}
#if defined(__HIPCC__)
// Shared-memory sign lookup table (HIP): an entry (one per sign byte b; for 7-bit sign formats per 7 bits with the
// parity bit folded in) is {m0, c0, m1, c1}: m = 0xFF in bytes whose sign bit is set (bits 0-3 for .x, 4-7 for .y),
// c = m & 0x01010101.  q = (g ^ m) + c is -g where the sign is set and g elsewhere; no byte carries into the next
// because no codebook entry has a zero byte (grids' bytes are 1..62), so it is bit-exact with signed8.
using SignEntry = uint4;
__device__ __forceinline__ void signed8t(uint32_t gx, uint32_t gy, const uint4 sg, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ sg.x) + sg.y;
    qy = (gy ^ sg.z) + sg.w;
}
__device__ __forceinline__ uint4 sign_entry(int i, bool parity) {
    uint32_t b = (uint32_t) i;
    if (parity) b ^= (__popc(b) & 1) << 7;
    const uint32_t m0 = __vcmpne4(((b & 15) * 0x01010101u) & 0x08040201u, 0),
                   m1 = __vcmpne4(((b >> 4) * 0x01010101u) & 0x08040201u, 0);
    return make_uint4(m0, m0 & 0x01010101u, m1, m1 & 0x01010101u);
}
#else
// Compact shared-memory sign lookup table (CUDA): uint2 {m0, m1} (8 bytes/entry: 1 KiB for 7-bit sign formats,
// 2 KiB for 8-bit) so all WW=1 small formats stay <= 48 KiB SMEM (2 blocks/SM on sm_86).  Bit-exact with signed8
// because all IQ codebook bytes are in 1..62 (no byte carries).
using SignEntry = uint2;
__device__ __forceinline__ void signed8t(uint32_t gx, uint32_t gy, const uint2 sg, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ sg.x) + (sg.x & 0x01010101u);
    qy = (gy ^ sg.y) + (sg.y & 0x01010101u);
}
__device__ __forceinline__ uint2 sign_entry(int i, bool parity) {
    uint32_t b = (uint32_t) i;
    if (parity) b ^= (__popc(b) & 1) << 7;
    const uint32_t m0 = __vcmpne4(((b & 15) * 0x01010101u) & 0x08040201u, 0),
                   m1 = __vcmpne4(((b >> 4) * 0x01010101u) & 0x08040201u, 0);
    return make_uint2(m0, m1);
}
#endif
// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
// W (X5): direct-selector form on gfx: p = low 3 bits of each nibble picks within the table half, bit 3 picks the half;
// exhaustively bit-exact over all 2^32 inputs (X5). Disable with -DSTRATA_W_NO_T16.
#if defined(__HIPCC__) && !defined(STRATA_W_NO_T16)
__device__ __forceinline__ uint32_t table16_one(uint32_t x, const uint32_t (&t)[4]) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t[1], t[0], p), b = __builtin_amdgcn_perm(t[3], t[2], p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    lo = table16_one(q4, t);
    hi = table16_one(q4 >> 4, t);
}
#else
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}
#endif

// Raw bytes of sub-block `ib` of the block at `bp` (IQ: the 256-value super-block, ib 0..7; Q2_0: the 64-value block,
// ib 0..1; IQ4_NL: the 32-value block).
// 32 bits at a 2-byte aligned address (one load when it is 4-byte aligned)
__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) {
    return ((uintptr_t) p & 3) == 0 ? *(const uint32_t*) p : ld32(p);
}
template <int T, int NW> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= raw_words(T), "raw words");
    if constexpr (T == T_IQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
        const uint8_t* qp = bp + 8 + 16 * ib;
        if (((uintptr_t) qp & 3) == 0) {
            const uint32_t* p32 = (const uint32_t*) qp;
            w[0] = __ldg(p32); w[1] = __ldg(p32 + 1); w[2] = __ldg(p32 + 2); w[3] = __ldg(p32 + 3);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) w[k] = ld32(qp + 4 * k);
        }
        const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
        w[4] = ld16(bp) | (ls << 16);
    } else if constexpr (T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[4] = ld16(bp);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        // qs: 32 bytes of the sub-block pair (ib / 2), the nibble chosen in convert; w[8] = d | dmin << 16; w[9]: the
        // scale/min bytes (get_scale_min_k4's: ib < 4: sc[ib], sc[ib + 4]; else sc[ib + 4], sc[ib - 4], sc[ib]), ib << 24
        constexpr int QS = T == T_Q4_K ? 16 : 48;
        const uint8_t* q = bp + QS + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
        w[8] = ld32a(bp);
        const uint8_t* sc = bp + 4;
        w[9] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                      : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
        w[9] |= (uint32_t) ib << 24;
        if constexpr (T == T_Q5_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) w[10 + k] = ld32a(bp + 16 + 4 * k);   // qh
        }
    } else if constexpr (T == T_Q6_K) {   // ql[128], qh[64], scales[16], d (210 B)
        const int h128 = ib >> 2, r = ib & 3;
        const uint8_t* ql = bp + 64 * h128 + 32 * (r & 1);
        const uint8_t* qh = bp + 128 + 32 * h128;
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(ql + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[8 + k] = ld32(qh + 4 * k);
        w[16] = ld16(bp + 208) | ((uint32_t) bp[192 + 2 * ib] << 16) | ((uint32_t) bp[192 + 2 * ib + 1] << 24);
        w[17] = (uint32_t) r;
    } else if constexpr (T == T_Q5_1) {   // d, m, qh, qs[16]
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(bp + 8 + 4 * k);
        w[4] = ld32a(bp + 4);
        w[5] = ld32a(bp);
    } else if constexpr (T == T_Q8_0) {   // d, qs[32]
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[8] = ld16(bp);
    } else {   // Q2_0
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    }
}

// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31).
template <int T, int NW>
__device__ __forceinline__ void convert(const uint32_t (&w)[NW], const uint8_t* grid, const uint32_t (&kv)[4],
                                        uint32_t (&q)[8], float& s0, float& s1, const SignEntry* sgn = nullptr) {
    if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const int ib = (int) (w[9] >> 24), sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) { sc = w[9] & 63; mn = (w[9] >> 8) & 63; }
        else {
            sc = ((w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2));   // sc[ib + 4] & 15 | (sc[ib - 4] >> 6) << 4
            mn = (((w[9]) >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2);   // sc[ib + 4] >> 4 | (sc[ib] >> 6) << 4
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
            if constexpr (T == T_Q5_K) q[k] |= ((w[10 + k] >> ib) & 0x01010101u) << 4;
        }
        s0 = half_at(w[8]) * (float) sc;
        s1 = -(half_at(w[8] >> 16) * (float) mn);
    } else if constexpr (T == T_Q6_K) {
        const int r = (int) w[17];
        const int ql_sh = (r >= 2) ? 4 : 0;
        const int qh_sh = 2 * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t lo4 = (w[k] >> ql_sh) & 0x0F0F0F0Fu;
            const uint32_t hi2 = ((w[8 + k] >> qh_sh) & 0x03030303u) << 4;
            q[k] = __vsub4(lo4 | hi2, 0x20202020u);
        }
        const float d = half_at(w[16]);
        s0 = d * (float) (int8_t) ((w[16] >> 16) & 0xFF);
        s1 = d * (float) (int8_t) ((w[16] >> 24) & 0xFF);
    } else if constexpr (T == T_Q5_1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            q[k] = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            q[4 + k] = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
        s0 = half_at(w[5]);
        s1 = half_at(w[5] >> 16);
    } else if constexpr (T == T_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = w[k];
        s0 = s1 = half_at(w[8]);
    } else if constexpr (T == T_IQ2_XXS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
            signed8t(e.x, e.y, sgn[(w[1] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == T_IQ2_XS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
            signed8t(e.x, e.y, sgn[(c >> 9) & 127], q[2 * l], q[2 * l + 1]);
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 16;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == T_IQ2_S) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
            signed8t(e.x, e.y, sgn[(w[1] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 24;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == T_IQ3_XXS) {
        const uint32_t* g = (const uint32_t*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            signed8t(g[i0], g[i1], sgn[(w[2] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == T_IQ3_S) {
        const uint32_t* g = (const uint32_t*) grid;
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            signed8t(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                     sgn[(w[2] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
        }
        s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
        s0 = s1 = T == T_IQ4_XS ? half_at(w[4]) * (float) ((int) (w[4] >> 16) - 32) : half_at(w[4]);
    } else {   // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        s0 = s1 = half_at(w[2]);
    }
}

template <int T> __host__ __device__ constexpr bool direct_decode() {
    return T == T_Q4_K || T == T_Q5_K || T == T_Q6_K;
}

// Load 16 bytes at a 2-byte aligned address via read-only cache.
// ALIGN16=true checks 16B alignment first (fast single uint4 load for Q4_K/Q5_K whose blocks are 16B multiples).
template <bool SAFE_TAIL, bool ALIGN16 = true>
__device__ __forceinline__ uint4 ld16B_ro(const uint8_t* p) {
    const uintptr_t a = (uintptr_t) p;
    if constexpr (ALIGN16) {
        if ((a & 15) == 0) return __ldg((const uint4*) p);
    }
    if ((a & 3) == 0) {
        const uint32_t* w = (const uint32_t*) p;
        return make_uint4(__ldg(w), __ldg(w + 1), __ldg(w + 2), __ldg(w + 3));
    }
    const uint32_t* w = (const uint32_t*) (p - 2);
    const uint32_t v0 = __ldg(w), v1 = __ldg(w + 1), v2 = __ldg(w + 2), v3 = __ldg(w + 3);
    const uint32_t v4 = SAFE_TAIL ? __ldg(w + 4) : (uint32_t) __ldg((const uint16_t*) (p + 14));
#if defined(__HIPCC__)
    return make_uint4((v0 >> 16) | (v1 << 16), (v1 >> 16) | (v2 << 16),
                      (v2 >> 16) | (v3 << 16), (v3 >> 16) | (v4 << 16));
#else
    return make_uint4(__funnelshift_r(v0, v1, 16), __funnelshift_r(v1, v2, 16),
                      __funnelshift_r(v2, v3, 16), __funnelshift_r(v3, v4, 16));
#endif
}

// Zero-spill direct half-sub-block decoder (16 values -> one uint4) for wide-block formats (Q4_K, Q5_K, Q6_K, Q8_0).
template <int T>
__device__ __forceinline__ uint4 decode_half_direct(const uint8_t* bp, int ib, int qh) {
    if constexpr (T == T_Q8_0) {
        return (qh == 0) ? ld16B_ro<true, false>(bp + 2) : ld16B_ro<false, false>(bp + 18);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        constexpr int QS = T == T_Q4_K ? 16 : 48;
        const uint8_t* qp = bp + QS + 32 * (ib >> 1) + 16 * qh;
        const int sh = 4 * (ib & 1);
        const uint4 raw = ld16B_ro<false, true>(qp);
        uint32_t q0 = (raw.x >> sh) & 0x0F0F0F0Fu;
        uint32_t q1 = (raw.y >> sh) & 0x0F0F0F0Fu;
        uint32_t q2 = (raw.z >> sh) & 0x0F0F0F0Fu;
        uint32_t q3 = (raw.w >> sh) & 0x0F0F0F0Fu;
        if constexpr (T == T_Q5_K) {
            const uint4 hb = ld16B_ro<true, true>(bp + 16 + 16 * qh);
            q0 |= ((hb.x >> ib) & 0x01010101u) << 4;
            q1 |= ((hb.y >> ib) & 0x01010101u) << 4;
            q2 |= ((hb.z >> ib) & 0x01010101u) << 4;
            q3 |= ((hb.w >> ib) & 0x01010101u) << 4;
        }
        return make_uint4(q0, q1, q2, q3);
    } else if constexpr (T == T_Q6_K) {
        const int h128 = ib >> 2, r = ib & 3;
        const uint8_t* ql = bp + 64 * h128 + 32 * (r & 1) + 16 * qh;
        const uint8_t* qhp = bp + 128 + 32 * h128 + 16 * qh;
        const int ql_sh = (r >= 2) ? 4 : 0;
        const int qh_sh = 2 * r;
        const uint4 rl = ld16B_ro<true, false>(ql);
        const uint4 rh = ld16B_ro<true, false>(qhp);
        const uint32_t q0 = __vsub4(((rl.x >> ql_sh) & 0x0F0F0F0Fu) | (((rh.x >> qh_sh) & 0x03030303u) << 4), 0x20202020u);
        const uint32_t q1 = __vsub4(((rl.y >> ql_sh) & 0x0F0F0F0Fu) | (((rh.y >> qh_sh) & 0x03030303u) << 4), 0x20202020u);
        const uint32_t q2 = __vsub4(((rl.z >> ql_sh) & 0x0F0F0F0Fu) | (((rh.z >> qh_sh) & 0x03030303u) << 4), 0x20202020u);
        const uint32_t q3 = __vsub4(((rl.w >> ql_sh) & 0x0F0F0F0Fu) | (((rh.w >> qh_sh) & 0x03030303u) << 4), 0x20202020u);
        return make_uint4(q0, q1, q2, q3);
    } else {
        return make_uint4(0, 0, 0, 0);
    }
}

template <int T>
__device__ __forceinline__ void decode_scales_direct(const uint8_t* bp, int ib, float& s0, float& s1) {
    if constexpr (T == T_Q8_0) {
        s0 = s1 = half_at(__ldg((const uint16_t*) bp));
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const uint32_t dm = ((uintptr_t) bp & 3) == 0 ? __ldg((const uint32_t*) bp)
                                                      : ((uint32_t) __ldg((const uint16_t*) bp) |
                                                         ((uint32_t) __ldg((const uint16_t*) (bp + 2)) << 16));
        const uint8_t* sc_p = bp + 4;
        uint32_t sc, mn;
        if (ib < 4) {
            sc = __ldg(sc_p + ib) & 63;
            mn = __ldg(sc_p + ib + 4) & 63;
        } else {
            sc = (__ldg(sc_p + ib + 4) & 0xF) | ((__ldg(sc_p + ib - 4) >> 6) << 4);
            mn = (__ldg(sc_p + ib + 4) >> 4) | ((__ldg(sc_p + ib) >> 6) << 4);
        }
        s0 = half_at(dm) * (float) sc;
        s1 = -(half_at(dm >> 16) * (float) mn);
    } else if constexpr (T == T_Q6_K) {
        const float d = half_at(__ldg((const uint16_t*) (bp + 208)));
        s0 = d * (float) (int8_t) __ldg(bp + 192 + 2 * ib);
        s1 = d * (float) (int8_t) __ldg(bp + 192 + 2 * ib + 1);
    }
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
    else return nullptr;
}
#endif

// One work item = (TR routed rows of expert e - one or two of group()'s 64-row tiles -, a block of WR weight rows);
// a persistent grid walks the batch's items.  GU: gate/up rows of WR / 2 features (format WT) against the rows'
// tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: down rows (format WT) against H, FP32 into
// `dm`.  Warp (wf, wt): weight rows 64 wf.. as four m16 tiles (GU: a tile = 8 features, gate rows as mma rows 0-7 and
// up rows as 8-15, so a lane holds gate and up of one feature), routed rows 16 wt.. as two n8.
template <int WT, bool GU, int WW, int NE_K = GU_ROWS_K, int FF_K = D_ROWS_K>
__global__ void __launch_bounds__(kernel_threads(WW), kernel_min_blocks(WW))
native_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
              const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm,
              int tile_filter = 0, const float* __restrict__ row_w = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int TH = kernel_threads(WW);
    constexpr int TR = tile_rows(WW), WR = weight_rows(WW);
    constexpr int AS = kernel_astages(WW, ASTAGES_DEV);
    constexpr int WSS = ws_floats_per_row(WT);
    constexpr int WT_BYTES = WR * WLD, WS_FLOATS = WR * WSS, ACT_STAGE = TR * AB;
    constexpr int NS = (GU ? NE_K : FF_K) / 64;           // 64-value stages along K
    constexpr int NFB = (GU ? 2 * FF_K : NE_K) / WR;      // weight-row blocks per tile
    constexpr int ACT_LD = NS * AB;                       // bytes per activation row
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr bool HMIN = has_min(WT);
    constexpr bool BLK256 = is_blk256(WT);
    constexpr bool BLK32 = is_blk32(WT);
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                               // [2][WR][WLD] decoded int8 weights
    float* ws = (float*) (smem + 2 * WT_BYTES);                       // [2][WR][WSS] their scales (per 16 or per 32)
    uint8_t* stages = (uint8_t*) (ws + 2 * WS_FLOATS);                // [AS][TR][AB] activations
    int* srow = (int*) (stages + AS * ACT_STAGE);                     // [TR] the activation row of each tile row
    uint8_t* sgrid = (uint8_t*) (srow + TR);                          // the codebook
    SignEntry* ssign = (SignEntry*) (sgrid + grid_bytes(WT));         // the sign masks

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += TH) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (sign_entries(WT) > 0) {
        constexpr bool PAR = sign_entries(WT) == 128;
        for (int i = tid; i < sign_entries(WT); i += TH) ssign[i] = sign_entry(i, PAR);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    // Local weight rows: m tile i of warp wf is rows 64 wf + 16 i.. (mma rows g and g + 8: rows +g and +8+g).  For
    // gate/up a tile is 8 features, its gate rows then its up rows, so a lane holds gate and up of one feature.  The
    // fragments come by ldmatrix: lane l gives the address of row (l & 7) of matrix l >> 3 - A: {rows 0-7, rows 8-15}
    // x {bytes 0-15, 16-31} of a 32-value chunk; B: {tokens nb0 + 0-7, + 8-15} x {bytes 0-15, 16-31}.
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    // this thread's decode unit: for wide direct formats (Q4_K/Q5_K/Q6_K/Q8_0) with TH == 4*WR (WW=1/WW=2),
    // all TH threads decode 16 values each with 6-reg register double-buffering across MMA.
    constexpr bool QUAD = (WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K) && (TH == 4 * WR);
    const bool dec = QUAD ? true : (tid < 2 * WR);
    const int ur = QUAD ? (tid >> 2) : (dec ? tid >> 1 : 0);
    const int uj = QUAD ? ((tid >> 1) & 1) : (tid & 1);
    const int uq = QUAD ? (tid & 1) : 0;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        const int off_in_e = row0 - tb.off[e];
        if (tile_filter == 0) {
            if (off_in_e % TR != 0) continue;                     // a 64-row tile inside an earlier item's TR rows
        } else {
            if ((off_in_e & 127) != 0) continue;
            const int rem = tb.off[e + 1] - row0;
            if (tile_filter == 1 ? (rem > 64) : (rem <= 64)) continue;
        }
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        if (!blob) continue;                                      // skipped expert (multi-pass resident/streamed walk)
        const int rbase = fb * WR;
        // local row ur: gate/up - feature (WR / 2) fb + 8 (ur >> 4) + (ur & 7), its up row when bit 3 is set
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {                  // the block of stage s's sub-block
            if constexpr (BLK256) return wrow + (s >> 2) * BS;
            else if constexpr (BLK32) return wrow + (2 * s + uj) * BS;
            else return wrow + s * BS;
        };
        auto sub = [&](int s) {
            if constexpr (BLK256) return 2 * (s & 3) + uj;
            else if constexpr (BLK32) return 0;
            else return uj;
        };
        // the weight bytes into L2 ahead of the register loads (one stage ahead only - less than a DRAM round trip):
        // gate/up PF super-blocks ahead (the row's two threads take a block's first and last line), down the whole row
        // slice at once
        constexpr int PF = 2;
        constexpr int SBB = BLK256 ? BS : (BLK32 ? 8 * BS : 4 * BS);   // bytes per 256 values of a row
        auto prefetch_sb = [&](int sb) {
            if (dec && sb < NE_K / 256) {
                if constexpr (QUAD) {
                    if (uq == 0) pf_l2(wrow + sb * SBB + (uj ? SBB - 1 : 0));
                    else if constexpr (SBB > 128) if (!uj) pf_l2(wrow + sb * SBB + 128);
                } else {
                    pf_l2(wrow + sb * SBB + (uj ? SBB - 1 : 0));
                    if constexpr (SBB > 192) if (!uj) pf_l2(wrow + sb * SBB + 128);
                }
            }
        };
        if (GU) {
#pragma unroll
            for (int sb = 0; sb < PF; ++sb) prefetch_sb(sb);
        } else if (dec && uq == 0) {
            for (size_t o = 128 * (size_t) uj; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, geo.d_row - 1));
        }
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
        __syncthreads();                                          // srow
        // the rows past the item's end are not loaded: a warp entirely past it skips the products, and the columns
        // of a partial one are never written (no reduction mixes columns)
        auto load_act = [&](int s) {
            uint8_t* st = stages + (s % AS) * ACT_STAGE;
            for (int c = tid; c < TR * 5; c += TH) {
                const int r = c / 5, q = c % 5;
                if (r < nrows) cp16(st + r * AB + q * 16, act + (size_t) srow[r] * ACT_LD + s * AB + q * 16);
            }
        };
        auto put_direct = [&](int stage, int buf) {
            if (!dec) return;
            const uint8_t* bp = unit(stage);
            const int ib = sub(stage);
            uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
            if constexpr (QUAD) {
                d[uq] = decode_half_direct<WT>(bp, ib, uq);
                if (uq == 0) {
                    float s0, s1;
                    decode_scales_direct<WT>(bp, ib, s0, s1);
                    if constexpr (K16 || HMIN) *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
                    else ws[buf * WS_FLOATS + ur * 2 + uj] = s0;
                }
            } else {
                d[0] = decode_half_direct<WT>(bp, ib, 0);
                d[1] = decode_half_direct<WT>(bp, ib, 1);
                float s0, s1;
                decode_scales_direct<WT>(bp, ib, s0, s1);
                if constexpr (K16 || HMIN) *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
                else ws[buf * WS_FLOATS + ur * 2 + uj] = s0;
            }
        };
        auto prefetch_quad = [&](int stage, uint4& nq, float& ns0, float& ns1) {
            if constexpr (QUAD) {
                const uint8_t* bp = unit(stage);
                const int ib = sub(stage);
                nq = decode_half_direct<WT>(bp, ib, uq);
                if (uq == 0) decode_scales_direct<WT>(bp, ib, ns0, ns1);
            }
        };
        auto commit_quad = [&](int buf, const uint4& nq, float ns0, float ns1) {
            if constexpr (QUAD) {
                uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
                d[uq] = nq;
                if (uq == 0) {
                    if constexpr (K16 || HMIN) *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(ns0, ns1);
                    else ws[buf * WS_FLOATS + ur * 2 + uj] = ns0;
                }
            }
        };
        auto prefetch_direct = [&](int stage, uint4& nq0, uint4& nq1, float& ns0, float& ns1) {
            if constexpr (direct_decode<WT>() && !QUAD) {
                if (!dec) return;
                const uint8_t* bp = unit(stage);
                const int ib = sub(stage);
                nq0 = decode_half_direct<WT>(bp, ib, 0);
                nq1 = decode_half_direct<WT>(bp, ib, 1);
                decode_scales_direct<WT>(bp, ib, ns0, ns1);
            }
        };
        auto commit_direct = [&](int buf, const uint4& nq0, const uint4& nq1, float ns0, float ns1) {
            if constexpr (direct_decode<WT>() && !QUAD) {
                if (!dec) return;
                uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
                d[0] = nq0;
                d[1] = nq1;
                if constexpr (K16 || HMIN) *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(ns0, ns1);
                else ws[buf * WS_FLOATS + ur * 2 + uj] = ns0;
            }
        };
        auto put = [&](const uint32_t (&raw)[direct_decode<WT>() ? 1 : raw_words(WT)], int buf) {
            if constexpr (!direct_decode<WT>()) {
                if (!dec) return;
                uint32_t q[8];
                float s0, s1;
                convert<WT>(raw, sgrid, kv, q, s0, s1, sign_entries(WT) > 0 ? ssign : nullptr);
                uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLD + 32 * uj);
                d[0] = make_uint4(q[0], q[1], q[2], q[3]);
                d[1] = make_uint4(q[4], q[5], q[6], q[7]);
                if constexpr (K16 || HMIN) *(float2*) (ws + buf * WS_FLOATS + ur * 4 + 2 * uj) = make_float2(s0, s1);
                else ws[buf * WS_FLOATS + ur * 2 + uj] = s0;
            }
        };
#pragma unroll
        for (int s = 0; s < AS - 1; ++s) {
            if (s < NS) load_act(s);
            cp_commit();
        }
        uint32_t raw[direct_decode<WT>() ? 1 : raw_words(WT)] = {};
        uint4 nxt_q = {}, nxt_q1 = {};
        float nxt_s0 = 0.0f, nxt_s1 = 0.0f;
        if constexpr (QUAD) {
            put_direct(0, 0);
            if (NS > 1) prefetch_quad(1, nxt_q, nxt_s0, nxt_s1);
        } else if constexpr (direct_decode<WT>()) {
            put_direct(0, 0);
            if (NS > 1) prefetch_direct(1, nxt_q, nxt_q1, nxt_s0, nxt_s1);
        } else {
            if (dec) load_unit<WT>(unit(0), sub(0), raw);
            put(raw, 0);
            if (dec) load_unit<WT>(unit(1), sub(1), raw);
        }
        // a warp whose rows are all past the tile's end only takes part in the loads
        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        for (int s = 0; s < NS; ++s) {
            cp_wait<AS - 2>();
            __syncthreads();
            if (s + AS - 1 < NS) load_act(s + AS - 1);
            cp_commit();
            if (GU && (s & 3) == 0) prefetch_sb((s >> 2) + PF);
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES;
                const float* S = ws + (s & 1) * WS_FLOATS;
                const uint8_t* sa = stages + (s % AS) * ACT_STAGE;
                // the stage's scales: per weight row WSS (per 16 or per 32 values), per routed row 2 (per 32)
                float2 dx[2][2];                                  // [n8 tile][column 2 tig + cc]
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int cc = 0; cc < 2; ++cc) dx[n][cc] = *(const float2*) (sa + (nb0 + 8 * n + 2 * tig + cc) * AB + 64);
                if constexpr (WT == T_Q2_0 && T75_DEV) {
                    // Turing, Q2_0: one d per 64 values, so the stage's two halves share their weight scale - each row's dot
                    // is d (dx_0 dot_0 + dx_1 dot_1): the activation scales per half, then d once
                    uint32_t bq0[4], bq1[4];                      // the two halves' {n0 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq0, sa + b_off);
                    ldsm4(bq1, sa + b_off + 32);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a0[4], a1[4];
                        ldsm4(a0, W + a_off + 16 * i * WLD);
                        ldsm4(a1, W + a_off + 16 * i * WLD + 32);
                        const float wa = S[(64 * wf + 16 * i + g) * WSS], wb = S[(64 * wf + 16 * i + 8 + g) * WSS];
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if (n == 1 && !on1) break;
                            int d0[4], d1[4];
                            mma32(d0, a0, bq0[2 * n], bq0[2 * n + 1]);
                            mma32(d1, a1, bq1[2 * n], bq1[2 * n + 1]);
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float t = fmaf(dx[n][q & 1].y, dotf(d1[q]), dx[n][q & 1].x * dotf(d0[q]));
                                acc[i][n][q] = fmaf(q < 2 ? wa : wb, t, acc[i][n][q]);
                            }
                        }
                    }
                } else
#pragma unroll
                for (int h = 0; h < 2; ++h) {                     // the stage's two 32-value halves
                    uint32_t bq[4];                               // {n0 bytes 0-15, n0 16-31, n1 0-15, n1 16-31}
                    ldsm4(bq, sa + b_off + 32 * h);
                    if constexpr (K16) {
                        const float dx00 = h ? dx[0][0].y : dx[0][0].x, dx01 = h ? dx[0][1].y : dx[0][1].x;
                        const float dx10 = on1 ? (h ? dx[1][0].y : dx[1][0].x) : 0.0f;
                        const float dx11 = on1 ? (h ? dx[1][1].y : dx[1][1].x) : 0.0f;
                        uint32_t a[4];
                        ldsm4(a, W + a_off + 32 * h);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t a_next[4];
                            if (i + 1 < 4) ldsm4(a_next, W + a_off + 16 * (i + 1) * WLD + 32 * h);
                            const float2 swa = *(const float2*) (S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                            const float2 swb = *(const float2*) (S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                            int d0a[4], d1a[4], d0b[4], d1b[4];
                            mma16(d0a, a[0], a[1], bq[0]);
                            mma16(d1a, a[2], a[3], bq[1]);
                            if (on1) {
                                mma16(d0b, a[0], a[1], bq[2]);
                                mma16(d1b, a[2], a[3], bq[3]);
                            }
                            acc[i][0][0] = fmaf(dx00, fmaf(swa.y, dotf(d1a[0]), swa.x * dotf(d0a[0])), acc[i][0][0]);
                            acc[i][0][1] = fmaf(dx01, fmaf(swa.y, dotf(d1a[1]), swa.x * dotf(d0a[1])), acc[i][0][1]);
                            acc[i][0][2] = fmaf(dx00, fmaf(swb.y, dotf(d1a[2]), swb.x * dotf(d0a[2])), acc[i][0][2]);
                            acc[i][0][3] = fmaf(dx01, fmaf(swb.y, dotf(d1a[3]), swb.x * dotf(d0a[3])), acc[i][0][3]);
                            if (on1) {
                                acc[i][1][0] = fmaf(dx10, fmaf(swa.y, dotf(d1b[0]), swa.x * dotf(d0b[0])), acc[i][1][0]);
                                acc[i][1][1] = fmaf(dx11, fmaf(swa.y, dotf(d1b[1]), swa.x * dotf(d0b[1])), acc[i][1][1]);
                                acc[i][1][2] = fmaf(dx10, fmaf(swb.y, dotf(d1b[2]), swb.x * dotf(d0b[2])), acc[i][1][2]);
                                acc[i][1][3] = fmaf(dx11, fmaf(swb.y, dotf(d1b[3]), swb.x * dotf(d0b[3])), acc[i][1][3]);
                            }
                            if (i + 1 < 4) { a[0] = a_next[0]; a[1] = a_next[1]; a[2] = a_next[2]; a[3] = a_next[3]; }
                        }
                    } else if constexpr (HMIN) {
                        const float dx00 = h ? dx[0][0].y : dx[0][0].x, dx01 = h ? dx[0][1].y : dx[0][1].x;
                        const float sa00 = *(const float*) (sa + (nb0 + 2 * tig) * AB + 72 + 4 * h);
                        const float sa01 = *(const float*) (sa + (nb0 + 2 * tig + 1) * AB + 72 + 4 * h);
                        const float dxs00 = dx00 * sa00, dxs01 = dx01 * sa01;
                        const float dx10 = on1 ? (h ? dx[1][0].y : dx[1][0].x) : 0.0f;
                        const float dx11 = on1 ? (h ? dx[1][1].y : dx[1][1].x) : 0.0f;
                        const float dxs10 = on1 ? dx10 * *(const float*) (sa + (nb0 + 8 + 2 * tig) * AB + 72 + 4 * h) : 0.0f;
                        const float dxs11 = on1 ? dx11 * *(const float*) (sa + (nb0 + 8 + 2 * tig + 1) * AB + 72 + 4 * h) : 0.0f;
                        uint32_t a[4];
                        ldsm4(a, W + a_off + 32 * h);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t a_next[4];
                            if (i + 1 < 4) ldsm4(a_next, W + a_off + 16 * (i + 1) * WLD + 32 * h);
                            const float2 swa = *(const float2*) (S + (64 * wf + 16 * i + g) * 4 + 2 * h);
                            const float2 swb = *(const float2*) (S + (64 * wf + 16 * i + 8 + g) * 4 + 2 * h);
                            int d0[4], d1[4];
                            mma32(d0, a, bq[0], bq[1]);
                            if (on1) mma32(d1, a, bq[2], bq[3]);
                            acc[i][0][0] = fmaf(swa.y, dxs00, fmaf(swa.x * dx00, dotf(d0[0]), acc[i][0][0]));
                            acc[i][0][1] = fmaf(swa.y, dxs01, fmaf(swa.x * dx01, dotf(d0[1]), acc[i][0][1]));
                            acc[i][0][2] = fmaf(swb.y, dxs00, fmaf(swb.x * dx00, dotf(d0[2]), acc[i][0][2]));
                            acc[i][0][3] = fmaf(swb.y, dxs01, fmaf(swb.x * dx01, dotf(d0[3]), acc[i][0][3]));
                            if (on1) {
                                acc[i][1][0] = fmaf(swa.y, dxs10, fmaf(swa.x * dx10, dotf(d1[0]), acc[i][1][0]));
                                acc[i][1][1] = fmaf(swa.y, dxs11, fmaf(swa.x * dx11, dotf(d1[1]), acc[i][1][1]));
                                acc[i][1][2] = fmaf(swb.y, dxs10, fmaf(swb.x * dx10, dotf(d1[2]), acc[i][1][2]));
                                acc[i][1][3] = fmaf(swb.y, dxs11, fmaf(swb.x * dx11, dotf(d1[3]), acc[i][1][3]));
                            }
                            if (i + 1 < 4) { a[0] = a_next[0]; a[1] = a_next[1]; a[2] = a_next[2]; a[3] = a_next[3]; }
                        }
                    } else if constexpr (WW == 1) {
                        // 256-thread 2-block/SM tile (128 regs/thread): prefetch next m16 fragment and issue both n8
                        // MMAs back-to-back without spilling.
                        uint32_t a[4];
                        ldsm4(a, W + a_off + 32 * h);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t a_next[4];
                            if (i + 1 < 4) ldsm4(a_next, W + a_off + 16 * (i + 1) * WLD + 32 * h);
                            const float wa0 = S[(64 * wf + 16 * i + g) * 2 + h];
                            const float wb0 = S[(64 * wf + 16 * i + 8 + g) * 2 + h];
                            int d0[4], d1[4];
                            mma32(d0, a, bq[0], bq[1]);
                            if (on1) mma32(d1, a, bq[2], bq[3]);
                            const float dx00 = h ? dx[0][0].y : dx[0][0].x, dx01 = h ? dx[0][1].y : dx[0][1].x;
                            acc[i][0][0] = fmaf(wa0 * dx00, dotf(d0[0]), acc[i][0][0]);
                            acc[i][0][1] = fmaf(wa0 * dx01, dotf(d0[1]), acc[i][0][1]);
                            acc[i][0][2] = fmaf(wb0 * dx00, dotf(d0[2]), acc[i][0][2]);
                            acc[i][0][3] = fmaf(wb0 * dx01, dotf(d0[3]), acc[i][0][3]);
                            if (on1) {
                                const float dx10 = h ? dx[1][0].y : dx[1][0].x, dx11 = h ? dx[1][1].y : dx[1][1].x;
                                acc[i][1][0] = fmaf(wa0 * dx10, dotf(d1[0]), acc[i][1][0]);
                                acc[i][1][1] = fmaf(wa0 * dx11, dotf(d1[1]), acc[i][1][1]);
                                acc[i][1][2] = fmaf(wb0 * dx10, dotf(d1[2]), acc[i][1][2]);
                                acc[i][1][3] = fmaf(wb0 * dx11, dotf(d1[3]), acc[i][1][3]);
                            }
                            if (i + 1 < 4) { a[0] = a_next[0]; a[1] = a_next[1]; a[2] = a_next[2]; a[3] = a_next[3]; }
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            uint32_t a[4];                        // {rows g, g + 8} x {bytes 0-15, 16-31}
                            ldsm4(a, W + a_off + 16 * i * WLD + 32 * h);
                            const float wa0 = S[(64 * wf + 16 * i + g) * 2 + h];
                            const float wb0 = S[(64 * wf + 16 * i + 8 + g) * 2 + h];
#pragma unroll
                            for (int n = 0; n < 2; ++n) {
                                if (n == 1 && !on1) break;
                                int d[4];
                                mma32(d, a, bq[2 * n], bq[2 * n + 1]);
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    const float p = (q < 2 ? wa0 : wb0) * (h ? dx[n][q & 1].y : dx[n][q & 1].x);
                                    acc[i][n][q] = fmaf(p, dotf(d[q]), acc[i][n][q]);
                                }
                            }
                        }
                    }
                }
            }
            // the next stage's weights (into the other buffer, read after the next barrier).  (Decoding them before
            // this stage's products instead was slower on the RTX 5070: a layer of 2048 / 3584 / 8192 tokens, IQ2_S
            // 5.2 / 9.5 / 17.5 ms -> 6.0 / 10.2 / 18.3.)
            if (s + 1 < NS) {
                if constexpr (QUAD) {
                    commit_quad((s + 1) & 1, nxt_q, nxt_s0, nxt_s1);
                    if (s + 2 < NS) prefetch_quad(s + 2, nxt_q, nxt_s0, nxt_s1);
                } else if constexpr (direct_decode<WT>()) {
                    commit_direct((s + 1) & 1, nxt_q, nxt_q1, nxt_s0, nxt_s1);
                    if (s + 2 < NS) prefetch_direct(s + 2, nxt_q, nxt_q1, nxt_s0, nxt_s1);
                } else {
                    put(raw, (s + 1) & 1);
                    if (dec && s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                }
            }
        }
        if constexpr (!GU) {
            static_assert(TH >= TR && 2 * WT_BYTES >= TR * (int) (sizeof(int) + sizeof(float)),
                          "direct_bo smem staging requires TH >= TR and 2*WT_BYTES >= TR*(int+float)");
            if (row_w != nullptr) {
                // Direct weighted scatter-accumulate into token buffer `dm` [T][2560]: reuse dead `wt` SMEM to stage
                // the tile's destination token indices and routing weights once per tile. All 8 lanes with the same
                // `tig` write consecutive columns `g = 0..7` of the same token (one 32B sector per atomicAdd).
                __syncthreads();
                int* stok = (int*) smem;
                float* sw = (float*) (stok + TR);
                if (tid < nrows) {
                    stok[tid] = src[row0 + tid];
                    sw[tid] = row_w[row0 + tid];
                }
                __syncthreads();
                if (!on0) continue;
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            float* dst = dm + (size_t) stok[r] * NE_K + rbase + 64 * wf + g;
                            const float wr = sw[r];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                atomicAdd(dst + 16 * i,     acc[i][n][c]     * wr);
                                atomicAdd(dst + 16 * i + 8, acc[i][n][2 + c] * wr);
                            }
                        }
                    }
                }
                continue;
            }
        }
        if (!on0) continue;
        if (GU) {
            // SwiGLU of feature (WR / 2) fb + 32 wf + 8 i + g (lane g of m tile i: rows 64 wf + 16 i + g and + 8), tile
            // rows nb0 + 8 n + 2 tig + c; H to int8 per row over the warp's 32 features (one 32-value half-block of the
            // down product's K)
            const int blk = WW * fb + wf;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                if (n == 1 && !on1) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        h[i] = gt / (1.0f + __expf(-gt)) * up;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    int qv[4], qsum = 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        qv[i] = __float2int_rn(h[i] * inv);
                        qsum += qv[i];
                    }
#pragma unroll
                    for (int o_sh = 4; o_sh < 32; o_sh <<= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o_sh);
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        uint8_t* o = out + (size_t) (row0 + r) * ((FF_K / 64) * AB) + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) qv[i];
                        if (g == 0) {
                            *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                            *(float*) (o + 72 + 4 * hh) = (float) qsum;
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = nb0 + 8 * n + 2 * tig + (q & 1);
                        if (r < nrows) dm[(size_t) (row0 + r) * NE_K + rbase + 64 * wf + 16 * i + 8 * (q >> 1) + g] = acc[i][n][q];
                    }
                }
        }
    }
#endif
}

#if defined(__HIPCC__)
// ---- Aurora (S23): the native packs' fused experts on gfx11 (RDNA3 / RDNA3.5) matrix cores, v_wmma_i32_16x16x16_iu8
// (wave32).  The CUDA kernel's arithmetic: a 32-value sub-block decoded to int8 (load_unit / convert above) and its
// scales; per 32 values the int32 dot starts from MAGIC (the C operand), so as_float(d) - 1.5 * 2^23 is the dot; the
// formats with a scale per 16 values take each 16-value k-step's dot alone.  Fragments (gfx11): A lane l holds the 16
// k of row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l the 16 k of column l % 16, C/D lane l holds
// D[2i + l / 16][l % 16].  Both operands are in natural order: the decoded weights (LDS, double-buffered) and the
// activations (quant_act_nat_kernel; read by each lane from global/L2, a stage ahead).
// A work item = NW_ROWS weight rows x a 64-row tile; 8 waves: 4 along the weight rows (32 each) x 2 along the tile
// (32 each), each 2 x 2 WMMA tiles.  Gate/up: local row r is feature r / 2, its gate (r even) or up (r odd) row, so a
// lane pair l, l + 16 holds gate and up of one feature.
// gfx12 (RDNA4: gfx1200 / gfx1201, wave32) has the same instruction with another layout (checked on gfx1201, R9700):
// A lane l holds A[l % 16][8 (l / 16) + j], B lane l B[8 (l / 16) + j][l % 16] (j = 0..7: 8 int8, two VGPRs, no
// replication), C/D lane l holds D[8 (l / 16) + i][l % 16].  A WMMA still contracts 16 k; lane half hi supplies k
// 8 hi .. 8 hi + 7 of them, so a 16-value k-step is still one WMMA (the K16 scales stay per WMMA).  NW_DROW is the
// D row of a lane's element i; on gfx12 a lane's 8 rows are consecutive, so a feature's gate (even local row) and up
// (odd) sit in one lane (elements 2j, 2j + 1) and the SwiGLU needs no cross-lane exchange.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_NAT_W11 1
#else
#define STRATA_NAT_W11 0
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_NAT_W12 1
#else
#define STRATA_NAT_W12 0
#endif
#define STRATA_NAT_WMMA (STRATA_NAT_W11 || STRATA_NAT_W12)
#if STRATA_NAT_W12
#define NW_DROW(i, hi) (8 * (hi) + (i))
#else
#define NW_DROW(i, hi) (2 * (i) + (hi))
#endif
// The VGPR cap of the occupancy variant (amdgpu_waves_per_eu).  8 was measured against a clang before 22; clang 22
// (ROCm 7.10) computes wrong results with it (#1180: gfx1100, every run), so from clang 22 the cap is off - except for
// gfx1151 on clang 23, where the capped kernels give the same bits and take less time (measured with ROCm 7.14.1's
// clang 23, hip_prefill_fused_iq, one layer, 2048-8192 tokens: gate/up IQ2_XXS / IQ3_XXS / IQ3_S / IQ4_XS with down
// Q2_0 / IQ4_NL 8-15%; IQ2_S / Q2_0 2-4%, from its Q2_0 down: IQ2_S's LDS leaves room for 3 blocks per WGP, so the
// compiler keeps its 238 VGPRs).  Two formats stay uncapped there: IQ2_XS gate/up spills 104 VGPRs under the cap and
// takes 61-66% more time, and Q8_0 down (18 spilled) took -1.9% to +1.9% time.  The test is the clang major version:
// other clang 23 builds are not measured, and clang 24 and newer keep the clang 22 rule.  NW_LB is the variant's
// template argument, the same in the host and every device pass (the launch names that instance); whether its cap
// applies is decided per architecture and format in the device pass (nw_capped).  -DSTRATA_W_LB=N sets the cap on
// every architecture and format.
#if defined(STRATA_W_LB)
constexpr int NW_LB = STRATA_W_LB;
#else
constexpr int NW_LB = 8;
#endif
constexpr bool nw_capped(int wt) {
#if defined(STRATA_W_LB) || !defined(__clang_major__) || __clang_major__ < 22
    (void) wt;
    return true;
#elif defined(__gfx1151__) && __clang_major__ == 23
    return wt != T_IQ2_XS && wt != T_Q8_0;
#else
    (void) wt;
    return false;
#endif
}
typedef int nw_i4 __attribute__((ext_vector_type(4)));
typedef int nw_i2 __attribute__((ext_vector_type(2)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));
constexpr int NW_ROWS = 128;
constexpr int NW_THREADS = 256;

// one A / B fragment: gfx11 16 int8 per lane (uint4), gfx12 8 (uint2)
#if STRATA_NAT_W12
typedef uint2 nw_frag;
typedef nw_i2 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint2 v) { return nw_ab{(int) v.x, (int) v.y}; }
#else
typedef uint4 nw_frag;
typedef nw_i4 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint4 v) { return nw_ab{(int) v.x, (int) v.y, (int) v.z, (int) v.w}; }
#endif
__device__ __forceinline__ nw_i8 nw_wmma(nw_ab a, nw_ab b, nw_i8 c) {
#if STRATA_NAT_W11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#elif STRATA_NAT_W12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    __builtin_trap();
    return c;
#endif
}

// W (X1): ALIAS = the H tile lives on the weight buffers (one extra barrier); LB > 0 = amdgpu_waves_per_eu(LB) (VGPR cap)
// where nw_capped(WT) says the cap applies.
// Disable both with -DSTRATA_W_NO_OCC (the launch sites then use <WT, GU, false, 0> and grid factor wgp_blocks).
template <int WT, bool GU, bool ALIAS = false, int LB = 0>
__global__ void __launch_bounds__(NW_THREADS) __attribute__((amdgpu_waves_per_eu(LB > 0 && nw_capped(WT) ? LB : 1)))
native_w11_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_WMMA
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = (GU ? 1280 : 2560) / NW_ROWS;     // work items per tile
    constexpr int ACT_LD = NS * AB;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    __shared__ __align__(16) uint8_t wtbuf[2 * NW_ROWS * WLD];
    uint8_t(*wt)[NW_ROWS][WLD] = reinterpret_cast<uint8_t(*)[NW_ROWS][WLD]>(wtbuf);
    __shared__ __align__(16) float ws[2][NW_ROWS][4];           // their scales per 16 values
    __shared__ __align__(16) uint8_t sgrid[GB];
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];                   // the signs of a sign byte, as byte masks
    __shared__ int srow[kTileRows];
    __shared__ float hs_sep[(GU && !ALIAS) ? kTileRows : 1][65];
    static_assert(!ALIAS || (size_t) kTileRows * 65 * 4 <= (size_t) 2 * NW_ROWS * WLD, "H tile must fit the weight buffers");
    float(*hs)[65] = ALIAS ? reinterpret_cast<float(*)[65]>(wtbuf) : hs_sep;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NW_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NW_THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int ur = tid >> 1, uj = tid & 1;                       // this thread's decode unit: row ur, sub-block uj
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        if (!blob) continue;
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (GU) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)], int buf) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            uint4* d = (uint4*) &wt[buf][ur][32 * uj];
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) &ws[buf][ur][2 * uj] = make_float2(s0, s1);
        };
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);             // rows past the tile's end repeat its last one
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
        __syncthreads();                                          // srow
        const bool on = 32 * wn < nrows;
        const uint8_t* brow[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) brow[nt] = act + (size_t) srow[32 * wn + 16 * nt + l16] * ACT_LD;
        float acc[2][2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;
        nw_frag bq[2][4];        // B per 16-value k-step: bq[nt][2 h + kk] = k 32 h + 16 kk .. (gfx12: this lane's 8 of them)
        float2 bx[2], bsum[2];   // the activation scales, and (the formats with a minimum) the codes' sums per 32 values
        auto fetch_b = [&](int s, nw_frag (&q)[2][4], float2 (&x)[2], float2 (&sm)[2]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#if STRATA_NAT_W12
                const uint2* p = reinterpret_cast<const uint2*>(brow[nt] + s * AB + 8 * hi);   // k 16 j + 8 hi .. + 7
                q[nt][0] = p[0]; q[nt][1] = p[2]; q[nt][2] = p[4]; q[nt][3] = p[6];
#else
                const uint4* p = reinterpret_cast<const uint4*>(brow[nt] + s * AB);
                q[nt][0] = p[0]; q[nt][1] = p[1]; q[nt][2] = p[2]; q[nt][3] = p[3];
#endif
                x[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 64);
                if constexpr (has_min(WT)) sm[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 72);
                else sm[nt] = make_float2(0.0f, 0.0f);
            }
        };
        if (on) fetch_b(0, bq, bx, bsum);
        for (int s = 0; s < NS; ++s) {
            __syncthreads();                                      // stage s's weights are in buffer s & 1
            nw_frag nbq[2][4];
            float2 nbx[2], nbsum[2];
            if (on && s + 1 < NS) fetch_b(s + 1, nbq, nbx, nbsum);
            if (on) {
                const int bf = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rb = 32 * wm + 16 * mt;
#if STRATA_NAT_W12
                        // k 32 h + 8 hi .. + 7 (A0) and 32 h + 16 + 8 hi .. + 7 (A1) of row rb + l16
                        const uint2* ap = reinterpret_cast<const uint2*>(&wt[bf][rb + l16][32 * h + 8 * hi]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[2]);
#else
                        const uint4* ap = reinterpret_cast<const uint4*>(&wt[bf][rb + l16][32 * h]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[1]);
#endif
                        float w0[8], w1[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 sw = *reinterpret_cast<const float2*>(&ws[bf][rb + NW_DROW(i, hi)][2 * h]);
                            w0[i] = sw.x; w1[i] = sw.y;
                        }
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float dx = h ? bx[nt].y : bx[nt].x;
                            const nw_ab B0 = nw_v(bq[nt][2 * h]), B1 = nw_v(bq[nt][2 * h + 1]);
                            const nw_i8 m = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
                            if constexpr (K16) {
                                const nw_i8 d0 = nw_wmma(A0, B0, m), d1 = nw_wmma(A1, B1, m);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float v = fmaf(w1[i], dotf(d1[i]), w0[i] * dotf(d0[i]));
                                    acc[mt][nt][i] = fmaf(dx, v, acc[mt][nt][i]);
                                }
                            } else {
                                const nw_i8 d = nw_wmma(A1, B1, nw_wmma(A0, B0, m));
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[mt][nt][i] = fmaf(w0[i] * dx, dotf(d[i]), acc[mt][nt][i]);
                                    if constexpr (has_min(WT)) acc[mt][nt][i] = fmaf(w1[i] * dx, h ? bsum[nt].y : bsum[nt].x, acc[mt][nt][i]);
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);                            // the other buffer: its readers passed this barrier
                __syncthreads();                                      // the writes of every thread are in LDS before the next stage reads them (#1180)
                if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bx[nt] = nbx[nt];
                        bsum[nt] = nbsum[nt];
#pragma unroll
                        for (int j = 0; j < 4; ++j) bq[nt][j] = nbq[nt][j];
                    }
                }
            }
        }
        if constexpr (GU) {
            if constexpr (ALIAS) __syncthreads();                 // every wave is done reading the weight buffers
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#if STRATA_NAT_W12
                        // lane l: local rows rb + 8 hi + i = features 16 wm + 8 mt + 4 hi + j, gate (i = 2j) and up (2j + 1)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                            hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + 4 * hi + j] = gt / (1.0f + __expf(-gt)) * up;
                        }
#else
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __shfl_xor_sync(0xffffffffu, acc[mt][nt][i], 16);
                            const float gt = acc[mt][nt][i];
                            if (hi == 0) hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + i] = gt / (1.0f + __expf(-gt)) * up;
                        }
#endif
                    }
            }
            __syncthreads();
            // H block fb (features 64 fb ..) to int8 per 32, natural order: a thread per (tile row, half)
            if (tid < 2 * kTileRows) {
                const int r = tid >> 1, hh = tid & 1;
                if (r < nrows) {
                    float am = 0.0f;
#pragma unroll 8
                    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    uint8_t* o = out + (size_t) (row0 + r) * (10 * AB) + (size_t) fb * AB;
                    uint32_t wd[8] = {};
                    int csum = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int c = __float2int_rn(hs[r][32 * hh + j] * inv);
                        csum += c;
                        wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                    }
                    uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                    o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                    o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                    *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                    *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;   // (the formats with a minimum)
                }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
#if STRATA_NAT_W12
                            // columns rbase + 32 wm + 16 mt + 8 hi .. + 7: contiguous, 32-byte aligned (dm: 16, checked in experts_native)
                            float4* d = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * 2560 + rbase + 32 * wm + 16 * mt + 8 * hi);
                            d[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                            d[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
#else
                            float* d = dm + (size_t) (row0 + r) * 2560 + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
#endif
                        }
                    }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

// STRATA_PF_F16=1 (gfx11): the other native formats on the F16 matrix cores - moe_f16_common.cuh's work item,
// staged activations and epilogues.  load_unit / convert decode each sub-block once into the weight tile in LDS (int8
// codes, the scales as half2), and each wave turns its own 16 rows into F16 before its products.  Gate/up rows 0..63
// are the item's gate rows, 64..127 its up rows; down rows are output rows.  The output differs from
// native_w11_kernel's (F16 products instead of int8 dots with float scales).
// gfx1151, IQ3_S / IQ4_NL, 16384 tokens x top 10 over 512 experts, one 128-expert launch (ms, native_w11_kernel ->
// this): gate/up 11.65 -> 9.87, down 6.11 -> 4.71; weights decoded to F16 in LDS (18 KB a block) were 9.83 and 5.71.
template <int WT, bool GU, int BN>
__global__ void __launch_bounds__(f16::THREADS)
native_f16_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_F16_DEVICE
    // (moe_fused_iq.cu has its own THREADS and AB: the f16 names are qualified where they collide)
    using namespace f16;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = GU ? GU_NFB : D_NFB;
    constexpr int RW = raw_words(WT);
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    constexpr int WLD8 = 80;   // bytes per weight row: 64 int8 codes + 16 (rows 80 bytes apart spread a fragment read)
    constexpr int W_BYTES = ROWS * WLD8 + 2 * ROWS * 4;   // the codes, then the (s0, s1) half2 per row and sub-block
    constexpr int STAGE_BYTES = W_BYTES + ActStage<BN>::BYTES;
    static_assert(GU_EPI_BYTES <= STAGE_BYTES && D_EPI_BYTES <= STAGE_BYTES, "the epilogues fit the stage");
    __shared__ __align__(16) uint8_t lds[STAGE_BYTES];
    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[BN];
    uint8_t* s_w = lds;
    auto* s_sc = reinterpret_cast<uint32_t*>(lds + ROWS * WLD8);
    auto* s_act = reinterpret_cast<uint4*>(lds + W_BYTES);
    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;

    int fb, e, row0, nrows;
    if (!work_item<BN, NFB>(b, tb.ts, tb.tiles, tb.off, blockIdx.x, fb, e, row0, nrows)) return;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += f16::THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += f16::THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int live_tiles = (nrows + 15) / 16;
    const uint8_t* blob = b.blob[e - b.e0];
    if (tid < BN) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;   // tokens; H by routed row
    __syncthreads();

    const int ur = tid >> 1, uj = tid & 1;   // this thread's decode unit: weight-tile row ur, sub-block uj of a stage
    const uint8_t* wrow = GU ? blob + (ur >= 64 ? geo.up_off : 0) + (size_t) (fb * 64 + (ur & 63)) * geo.gu_row
                             : blob + geo.down_off + (size_t) (fb * ROWS + ur) * geo.d_row;
    const auto unit = [&](int s) -> const uint8_t* {
        if (GU) return wrow + (s >> 2) * BS;
        return (WT == T_IQ4_NL || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
    };
    const auto sub = [&](int s) { return GU ? 2 * (s & 3) + uj : uj; };
    uint32_t raw[RW];
    ActStage<BN> as;
    as.init(act, GU ? GU_ACT_LD : H_LD, srow, tid);
    const auto fetch_stage = [&](int s) {
        load_unit<WT>(unit(s), sub(s), raw);
        as.fetch(s);
    };
    // the sub-block as int8 codes and its scales into the weight tile
    const auto commit_stage = [&]() {
        uint32_t q[8];
        float s0, s1;
        convert<WT, RW>(raw, sgrid, kv, q, s0, s1, ssign);
        uint4* d = reinterpret_cast<uint4*>(s_w + ur * WLD8 + 32 * uj);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        s_sc[uj * ROWS + ur] = __builtin_bit_cast(uint32_t, __floats2half2_rn(s0, K16 ? s1 : s0));
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // int8 codes to F16 per wave (gufo's Q8_0 decode): the sign bit flipped carries q + 128, a byte permute makes it
    // the mantissa of 1024 (exact), minus 1152 is q, then one packed multiply by the sub-block's scale
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f), zero2 = __floats2half2_rn(0.0f, 0.0f);
    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4* wp = reinterpret_cast<const uint4*>(s_w + row * WLD8);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const uint4 c0 = wp[2 * kb], c1 = wp[2 * kb + 1];
            const __half2 sc = __builtin_bit_cast(__half2, s_sc[kb * ROWS + row]);
            const __half2 sc0 = __low2half2(sc), sc1 = __high2half2(sc);
            const uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            uint32_t hw[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // values 4i .. 4i + 3 (s0: values 0-15, s1: 16-31)
                const uint32_t c = words[i] ^ 0x80808080u;
                const uint32_t p0 = __builtin_amdgcn_perm(c, 0x64646464u, 0x01050004u);
                const uint32_t p1 = __builtin_amdgcn_perm(c, 0x64646464u, 0x03070206u);
                const __half2 s2 = i < 4 ? sc0 : sc1;
                hw[2 * i] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), s2, zero2));
                hw[2 * i + 1] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), s2, zero2));
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hw[0], 32);
            __builtin_memcpy(&a_hi, &hw[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    if constexpr (GU) gu_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, out);
    else down_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}
#endif  // __HIPCC__

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// per device: whether every kernel here runs (sm_80+, device code in this build, fits), and their occupancy
struct DevInfo {
    bool done = false, ok = false;
    bool w12 = false;   // gfx12 (RDNA4): the native kernels only - the Q2_0 pack's (moe_fused.cu) are not ported there
    bool t75 = false;   // Turing (STRATA_PF_FUSED_SM75): the Q2_0 / Q2_0 layers only (what was set up and checked there)
    int sms = 0, occ = 1, occ1_small = 0, occ1_big = 0;
    int occ1_t[64][2] = {};   // per-(type, GU) exact WW=1 occupancy on sm_80+
    bool occ1_set[64][2] = {};
    int occ2_t[64][2] = {};   // per-(type, GU) exact WW=2 occupancy on sm_80+
    int occ4_t[64][2] = {};   // per-(type, GU) exact WW=4 occupancy on sm_80+
};
std::mutex g_mu;
DevInfo g_dev[32];

#if !defined(__HIPCC__)
// the activation stages of native_kernel on the current device: its ASTAGES_DEV (2 below sm_80)
int host_astages() {
    static int per[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return ASTAGES; }
    if (!per[dev]) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        per[dev] = strata::cc_major_of(major) < 8 ? 2 : ASTAGES;
    }
    return per[dev];
}
template <int T, bool GU, int WW, int NE_K = GU_ROWS_K, int FF_K = D_ROWS_K> bool setup_ww(int& occ) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kernel<T, GU, WW, NE_K, FF_K>) != cudaSuccess || fa.ptxVersion < 75) return false;
    if (cudaFuncSetAttribute(native_kernel<T, GU, WW, NE_K, FF_K>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int) smem_bytes(T, WW, host_astages())) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kernel<T, GU, WW, NE_K, FF_K>, kernel_threads(WW),
                                                      smem_bytes(T, WW, host_astages())) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
}
template <int T, bool GU, int NE_K = GU_ROWS_K, int FF_K = D_ROWS_K>
bool setup_one(int& occ, int* occ1_small = nullptr, int* occ1_big = nullptr, DevInfo* di = nullptr) {
    int o4 = 1 << 20, o2 = 1 << 20;
    const bool ok4 = setup_ww<T, GU, 4, NE_K, FF_K>(o4);
    const bool ok2 = ok4 && setup_ww<T, GU, 2, NE_K, FF_K>(o2);
    const bool ok = ok4 && ok2;
    if (ok) {
        occ = std::min(occ, std::min(o4, o2));
        if (di != nullptr) {
            int& s4 = di->occ4_t[T & 63][GU ? 1 : 0];
            s4 = s4 == 0 ? o4 : std::min(s4, o4);
            int& s2 = di->occ2_t[T & 63][GU ? 1 : 0];
            s2 = s2 == 0 ? o2 : std::min(s2, o2);
        }
        int o1 = 1 << 20;
        const bool ok1 = setup_ww<T, GU, 1, NE_K, FF_K>(o1);
        const int eff = (ok1 && o1 < (1 << 20)) ? o1 : 0;
        if (di != nullptr) {
            int& slot = di->occ1_t[T & 63][GU ? 1 : 0];
            bool& seen = di->occ1_set[T & 63][GU ? 1 : 0];
            slot = seen ? std::min(slot, eff) : eff;
            seen = true;
        }
        if (occ1_small && occ1_big) {
            const bool is_small = smem_bytes(T, 1, host_astages()) <= 49152;
            int* dst = is_small ? occ1_small : occ1_big;
            if (ok1) *dst = std::min(*dst, o1);
            else *dst = 0;
        }
    }
    return ok;
}
#endif

#if defined(__HIPCC__)
// Resident blocks per multiprocessor for the gfx11 WMMA prompt-expert kernels' persistent grids.  HIP counts a gfx11
// WGP (two CUs, which these kernels use as one in the default WGP mode) as one multiprocessor, and the occupancy query
// answers 1 block for these kernels where 2 run side by side - so the grid was half the GPU's room.  gfx1151 (20
// WGPs), 8192 tokens x top 10, IQ3_S / IQ4_NL, one layer: 1 block per WGP 60.7 ms, 2 44.7, 3 49.9, 4 45.2 (the same
// work items and arithmetic: the results do not change).  STRATA_PF_OCC=N sets the blocks per WGP (an experiment knob).
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}
// The occupancy variants' (W, X1) blocks per WGP: as many as are resident at once, so the persistent grid has no second
// wave.  gfx12 (a WGP: 128 KB of LDS, 1536 VGPRs per SIMD; the compiler's occupancy, -Rpass-analysis=kernel-resource-usage,
// clang 23): gate/up IQ2_S (37,120 B of LDS) and IQ2_XS (203 VGPRs) 3, every other one 4.  R9700, IQ2_S / IQ4_NL, one
// layer, 4 runs each: 4K 8.80-8.93 ms at 4, 8.18-8.33 at 3; 16K -3%; IQ3_S / IQ4_NL 2-3% slower at 3.  gfx11 keeps 4
// (measured on gfx1151).  Not from the occupancy API: it counts 64 KB of LDS per multiprocessor (37,120 B -> 1 block).
// STRATA_PF_OCC_W=N sets it for every occupancy variant (an experiment knob).
static int occ_blocks(bool w12, int type, bool gu) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC_W");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env > 0) return env;
    return w12 && gu && (type == T_IQ2_S || type == T_IQ2_XS) ? 3 : 4;
}
#endif
const DevInfo& dev_info() {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.done) return d;
    d.done = true;
#if defined(STRATA_HIP_GFX906)
    // gfx906 reports compute capability 9.0 through HIP, but the mma.sync bodies above are CUDA sm_80+ only and
    // empty in a hipcc build: never available here (the prompt path keeps its own expert GEMMs)
    return d;
#elif defined(__HIPCC__)
    {   // gfx11 / gfx12 with this build's code: the WMMA kernels (one occupancy for all: the same shape and LDS budget)
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceProp prop;
        hipFuncAttributes fa{};
        const bool props = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        d.w12 = props && strata::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName);
        // the arch lists of STRATA_NAT_W11 / STRATA_NAT_W12 (gfx_arch.hpp: never a prefix - another gfx11 / gfx12 part
        // has the trapping body, which hipFuncGetAttributes and the occupancy query still accept).  And the body this
        // build loaded for the device is the real one: the __builtin_trap() stub (a gfx11-generic / gfx12-generic or
        // SPIR-V build on a listed card) declares no LDS, the real kernel at least its weight buffers.
        if (!props || !(strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) || d.w12) ||
            hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_w11_kernel<T_IQ3_XXS, true>)) != hipSuccess ||
            fa.sharedSizeBytes < (size_t) 2 * NW_ROWS * WLD) {
            cudaGetLastError();
            return d;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_w11_kernel<T_IQ2_S, true>, NW_THREADS, 0) != hipSuccess)
            o = 0;
        d.ok = o >= 1;
        d.occ = d.ok ? o : 1;
        cudaGetLastError();
        return d;
    }
#else
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    major = strata::cc_major_of(major);   // STRATA_EMULATE_CC counts (tests)
    minor = strata::cc_minor_of(minor);
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    // Turing (sm_75): the same kernels with plain copies and m8n8k16 MMAs, opt-in (STRATA_PF_FUSED_SM75=1)
    static const bool sm75 = [] { const char* v = std::getenv("STRATA_PF_FUSED_SM75"); return v != nullptr && v[0] == '1'; }();
    if (major < 8 && !(major == 7 && minor == 5 && sm75)) return d;
    int occ = 1 << 20;
    if (major < 8) {   // Turing: the canonical Q2_0 pack's kernels (the codebook formats' do not fit 64 KB at 4 warps a row)
        d.t75 = true;
        d.ok = setup_one<T_Q2_0, true>(occ) && setup_one<T_Q2_0, false>(occ);
        d.occ = d.ok ? occ : 1;
        cudaGetLastError();
        return d;
    }
    int occ1_s = 1 << 20, occ1_b = 1 << 20;
    d.ok = setup_one<T_IQ2_XXS, true>(occ, &occ1_s, &occ1_b, &d) && setup_one<T_IQ2_XS, true>(occ, &occ1_s, &occ1_b, &d) &&
           setup_one<T_IQ2_S, true>(occ, &occ1_s, &occ1_b, &d) && setup_one<T_IQ3_XXS, true>(occ, &occ1_s, &occ1_b, &d) &&
           setup_one<T_IQ3_S, true>(occ, &occ1_s, &occ1_b, &d) && setup_one<T_IQ4_XS, true>(occ, &occ1_s, &occ1_b, &d) &&
           setup_one<T_Q4_K, true>(occ, nullptr, nullptr, &d) && setup_one<T_Q5_K, true>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q6_K, true>(occ, nullptr, nullptr, &d) && setup_one<T_Q8_0, true>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q2_0, false>(occ, &occ1_s, &occ1_b, &d) && setup_one<T_IQ4_NL, false>(occ, &occ1_s, &occ1_b, &d) &&
           setup_one<T_Q5_1, false>(occ, nullptr, nullptr, &d) && setup_one<T_Q8_0, false>(occ, nullptr, nullptr, &d) &&
           // Qwen4-35B-A3B (n_embd=2048, n_ff=512)
           setup_one<T_IQ2_XXS, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ2_XS, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ2_S, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ3_XXS, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ3_S, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ4_XS, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q4_K, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q5_K, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q6_K, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q8_0, true, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q2_0, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ4_NL, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ3_XXS, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ3_S, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_IQ4_XS, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q4_K, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q5_K, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q6_K, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q5_1, false, 2048, 512>(occ, nullptr, nullptr, &d) &&
           setup_one<T_Q8_0, false, 2048, 512>(occ, nullptr, nullptr, &d);
    d.occ = d.ok ? occ : 1;
    d.occ1_small = (d.ok && occ1_s > 0 && occ1_s < (1 << 20)) ? occ1_s : 0;
    d.occ1_big = (d.ok && occ1_b > 0 && occ1_b < (1 << 20)) ? occ1_b : 0;
    cudaGetLastError();
#endif
    return d;
}

// opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (the output differs from the FP16
// expert path's at rounding level; KL-gated, see aurora_s23.md)
bool kq_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
// STRATA_PF_F16=1 (gfx11): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's)
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0; }
bool gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
#if !defined(__HIPCC__)
           || (t == T_Q2_0 && dev_info().t75)   // the canonical Q2_0 pack's gate/up: Turing opt-in only (sm_80+ keeps MMQ for it)
           || (!dev_info().t75 && (t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_Q8_0))
#endif
#if defined(__HIPCC__)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())   // the gfx11 kernels only
#endif
        ;
}
bool d_covered(int t, int n_ff = 640) {
    if (t == T_Q2_0 || t == T_IQ4_NL) return true;
#if !defined(__HIPCC__)
    if (!dev_info().t75) {
        if (t == T_Q5_1 || t == T_Q8_0) return true;
        if ((n_ff % 256) == 0 &&
            (t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS || t == T_IQ3_XXS || t == T_IQ3_S))
            return true;
    }
#else
    (void) n_ff;
    if ((t == T_Q5_1 || t == T_Q8_0) && kq_on()) return true;
#endif
    return false;
}
// d_covered on this device: STRATA_PF_F16=1 also takes Q8_0 down on gfx11 without STRATA_PF_FUSED_KQ - the F16 kernel
// has no minimum term, and its output already differs from the int8 kernels' (UD-IQ4_XS: the five Q8_0-down layers
// would otherwise leave the fused path for MMQ).
bool d_covered_on(int t, const DevInfo& d, int n_ff = 640) {
#if defined(__HIPCC__)
    if (t == T_Q8_0 && !d.w12 && f16::requested()) return true;
#endif
    (void) d;
    return d_covered(t, n_ff);
}

#if defined(__HIPCC__)
int host_astages() { return ASTAGES; }   // (#2145 defines it for CUDA above; HIP keeps the one depth)
#endif
template <int T, bool GU, int NE_K = GU_ROWS_K, int FF_K = D_ROWS_K>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s, int tile_filter = 0,
            const float* row_w = nullptr) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4, NE_K, FF_K><<<grid, kernel_threads(4), smem_bytes(T, 4, host_astages()), s>>>(b, g, tb, a, src, o, dm, tile_filter, row_w);
    else if (ww == 2) native_kernel<T, GU, 2, NE_K, FF_K><<<grid, kernel_threads(2), smem_bytes(T, 2, host_astages()), s>>>(b, g, tb, a, src, o, dm, tile_filter, row_w);
    else native_kernel<T, GU, 1, NE_K, FF_K><<<grid, kernel_threads(1), smem_bytes(T, 1, host_astages()), s>>>(b, g, tb, a, src, o, dm, tile_filter, row_w);
}

// The work item's shape for a layer of `n` routed rows over `n_expert` experts:
// - When 256-thread WW = 1 reaches >= 2 blocks/SM occupancy:
//   - For avg > 40 (Zipfian real prompts with both hot >64-row and cold <=64-row experts), hybrid dispatch (ww = -1)
//     runs WW = 4 (256x64, 4x fewer blocks) on <=64-row tiles and WW = 1 (64x128, 2 blocks/SM) on >64-row tiles
//     (bit-identical to single-pass WW = 4/2/1; STRATA_PF_FUSED_HYBRID=0 forces single-pass WW = 1).
//   - For avg <= 40, WW = 1 (2 blocks/SM) wins across 256..2048 tokens (-13% to -23% vs WW = 4, bit-exact).
// - Fallback when occ1 < 2 (e.g. Turing / big codebook): WW = 2 for avg > 56 && avg <= 112, else WW = 4.
// STRATA_PF_FUSED_TILE=64|128|1 forces single-pass WW = 4|2|1.
int pick_ww(int64_t n, int n_expert, int occ1) {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TILE");
        const int t = v ? std::atoi(v) : 0;
        return t == 64 ? 4 : t == 128 ? 2 : t == 1 ? 1 : 0;
    }();
    static const int hybrid_mode = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_HYBRID");
        return v == nullptr || v[0] == '\0' ? 1 : std::atoi(v);
    }();
    if (forced == 1 && occ1 > 0) return 1;
    if (forced == 2 || forced == 4) return forced;
    const double avg = (double) n / std::max(n_expert, 1);
    if (occ1 >= 2) return (hybrid_mode > 0 && avg > 40.0) ? (hybrid_mode == 2 ? -2 : -1) : 1;
    return avg > 56.0 && avg <= 112.0 ? 2 : 4;
}

}  // namespace

bool native_supported(int gu_type, int d_type, int n_embd, int n_ff) {
#if defined(__HIPCC__)
    if (n_embd != 2560 || n_ff != 640) return false;
#else
    const bool geom_ok = (n_embd == 2560 && n_ff == 640) || (n_embd == 2048 && n_ff == 512);
    if (!geom_ok) return false;
#endif
    static const bool off = [] {   // STRATA_PF_FUSED_NATIVE=0: the native packs keep MMQ under STRATA_PF_FUSED=1 (A/B)
        const char* v = std::getenv("STRATA_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    // gfx12: fused::available() (the Q2_0 pack's expert_w11_kernel, not ported) stays false, so requested() does too; the
    // same opt-in (STRATA_PF_FUSED=1) is read here.  Every other device: requested() as before.
    // unset: on by default on gfx12 for IQ3_S and IQ3_XXS gate/up only (R9700: prompt +13..+20%, first-token KL against the FP16 prompt
    // path equal to MMQ's within noise, 96 prompts each); STRATA_PF_FUSED=0 turns it off, =1 keeps the opt-in for every covered format
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    if (off || env == 0 || !gu_covered(gu_type)) return false;
#if !defined(__HIPCC__)
    // CUDA sm_80+: native fused int8 kernels are on by default when STRATA_PF_FUSED is unset (eliminates host
    // routing sync, dequant, and shrinks MoE scratch; STRATA_PF_FUSED=0 restores MMQ). Turing (sm_75) keeps
    // explicit opt-in for Q2_0 only.
    const DevInfo& d = dev_info();
    if (!d.ok || !d_covered_on(d_type, d, n_ff)) return false;
    if (d.t75) return n_embd == 2560 && n_ff == 640 && env == 1 && gu_type == T_Q2_0 && d_type == T_Q2_0 && requested();
    return env < 0 ? true : requested();
#else
    if (env < 0 && gu_type != T_IQ3_S && gu_type != T_IQ3_XXS) return false;   // default: only these two
    const DevInfo& d = dev_info();
    if (!d.ok || !d_covered_on(d_type, d, n_ff)) return false;
    if (env < 0) return d.w12;
    return requested() || d.w12;
#endif
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act_native");
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream, const float* row_w) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    if (!d.ok || !gu_covered(g.gu_type) || !d_covered_on(g.d_type, d, g.n_ff)) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d (geom %d/%d) are not covered here\n",
                     g.gu_type, g.d_type, g.n_embd, g.n_ff);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
#if defined(__HIPCC__)
    (void) row_w;
    {
        const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
        // W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types whose
        // kernels do not spill under the cap (measured: gate/up IQ2_*, IQ3_*, IQ4_XS 0-5 regs; down IQ4_NL 11, Q8_0 / Q2_0 0;
        // Q4_K / Q5_K gate/up and Q5_1 down spill 100+ and keep the old launch).
        // Those counts are from a clang before 22; from clang 22 nw_capped decides which of these kernels get the cap
        // (above NW_LB), and the launch is the same.
#ifdef STRATA_W_NO_OCC
        const bool occ_gu = false, occ_d = false;
#else
        const bool occ_gu = g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                            g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS;
        const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL;
#endif
        if (d.w12 && (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {   // gfx12's down store: two float4 per lane
            std::fprintf(stderr, "prefill fused experts (native): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
            std::exit(1);
        }
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (1280 / NW_ROWS),
                                                           (int64_t) d.sms * (occ_gu ? occ_blocks(d.w12, g.gu_type, true) : wgp_blocks(d.occ)));
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (2560 / NW_ROWS),
                                                          (int64_t) d.sms * (occ_d ? occ_blocks(d.w12, g.d_type, false) : wgp_blocks(d.occ)));
        const uint8_t* xa8 = (const uint8_t*) xa;
        uint8_t* ha8 = (uint8_t*) ha;
#define STRATA_NW_GU(T) do { if (occ_gu) native_w11_kernel<T, true, true, NW_LB><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); else native_w11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); } while (0)
        // STRATA_PF_F16=1: gfx11's F16 matrix cores - the K-quants' kernels (moe_f16_kq.cu) and native_f16_kernel for
        // f16_gu / f16_d (gfx12's WMMA layout differs, so it keeps the int8 kernels)
        const bool f16 = !d.w12 && f16::requested();
        const bool f16_wide = f16::pick_bn(n, n_expert) == 2 * kTileRows;
#define STRATA_F16_LAUNCH(T, GU, NFB, ACT, OUT, DM) do { \
    const unsigned grid_f = (unsigned) std::max<int64_t>(1, tiles * (NFB)); \
    if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    else native_f16_kernel<T, GU, kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
} while (0)
        if (f16 && f16kq::covers(g.gu_type)) f16kq::gate_up(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, xa8, src, ha8, s);
        else if (f16 && f16_gu(g.gu_type)) {
#define STRATA_F16_GU(T) STRATA_F16_LAUNCH(T, true, f16::GU_NFB, xa8, ha8, nullptr)
            switch (g.gu_type) {
                case T_IQ2_XXS: STRATA_F16_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_F16_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_F16_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_F16_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_F16_GU(T_IQ3_S); break;
                default: STRATA_F16_GU(T_IQ4_XS); break;
            }
#undef STRATA_F16_GU
        }
        else switch (g.gu_type) {
            case T_IQ2_XXS: STRATA_NW_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_NW_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_NW_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_NW_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_NW_GU(T_IQ3_S); break;
            case T_Q4_K: STRATA_NW_GU(T_Q4_K); break;
            case T_Q5_K: STRATA_NW_GU(T_Q5_K); break;
            default: STRATA_NW_GU(T_IQ4_XS); break;
        }
#undef STRATA_NW_GU
#define STRATA_NW_D(T) do { if (occ_d) native_w11_kernel<T, false, true, NW_LB><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); else native_w11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); } while (0)
        if (f16 && f16kq::covers_down(g.d_type)) f16kq::down(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, ha8, dm, s);
        else if (f16 && f16_d(g.d_type)) {
            if (g.d_type == T_Q2_0) STRATA_F16_LAUNCH(T_Q2_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q8_0) STRATA_F16_LAUNCH(T_Q8_0, false, f16::D_NFB, ha8, nullptr, dm);
            else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
        }
        else if (g.d_type == T_Q2_0) STRATA_NW_D(T_Q2_0);
        else if (g.d_type == T_Q5_1) STRATA_NW_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) STRATA_NW_D(T_Q8_0);
        else STRATA_NW_D(T_IQ4_NL);
#undef STRATA_NW_D
#undef STRATA_F16_LAUNCH
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#endif
    const int occ1_gu = d.occ1_t[g.gu_type & 63][1];
    const int occ1_d = d.occ1_t[g.d_type & 63][0];
    const int occ2_gu = d.occ2_t[g.gu_type & 63][1] > 0 ? d.occ2_t[g.gu_type & 63][1] : d.occ;
    const int occ4_gu = d.occ4_t[g.gu_type & 63][1] > 0 ? d.occ4_t[g.gu_type & 63][1] : d.occ;
    const int occ2_d = d.occ2_t[g.d_type & 63][0] > 0 ? d.occ2_t[g.d_type & 63][0] : d.occ;
    const int occ4_d = d.occ4_t[g.d_type & 63][0] > 0 ? d.occ4_t[g.d_type & 63][0] : d.occ;
    const int ww_gu = pick_ww(n, n_expert, occ1_gu);
    const int ww_d = pick_ww(n, n_expert, occ1_d);
    const bool is_2048 = (g.n_embd == 2048 && g.n_ff == 512);
    const int gu_out_rows = is_2048 ? 1024 : 1280;
    const int d_out_rows = is_2048 ? 2048 : 2560;
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    auto run_gu = [&](int ww, int occ, int tf) {
        const unsigned grid = (unsigned) std::min<int64_t>(tiles * (gu_out_rows / weight_rows(ww)), (int64_t) d.sms * std::max(occ, 1));
        if (is_2048) {
            switch (g.gu_type) {
                case T_IQ2_XXS: launch<T_IQ2_XXS, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_IQ2_XS: launch<T_IQ2_XS, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_IQ2_S: launch<T_IQ2_S, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_IQ3_XXS: launch<T_IQ3_XXS, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_IQ3_S: launch<T_IQ3_S, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q4_K: launch<T_Q4_K, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q5_K: launch<T_Q5_K, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q6_K: launch<T_Q6_K, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q8_0: launch<T_Q8_0, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                default: launch<T_IQ4_XS, true, 2048, 512>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
            }
        } else {
            switch (g.gu_type) {
                case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_IQ2_S: launch<T_IQ2_S, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_IQ3_S: launch<T_IQ3_S, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q2_0: launch<T_Q2_0, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q4_K: launch<T_Q4_K, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q5_K: launch<T_Q5_K, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q6_K: launch<T_Q6_K, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                case T_Q8_0: launch<T_Q8_0, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
                default: launch<T_IQ4_XS, true>(ww, grid, b, g, tb, xa, src, ha, nullptr, s, tf); break;
            }
        }
    };
    auto run_d = [&](int ww, int occ, int tf) {
        const unsigned grid = (unsigned) std::min<int64_t>(tiles * (d_out_rows / weight_rows(ww)), (int64_t) d.sms * std::max(occ, 1));
        if (is_2048) {
            switch (g.d_type) {
                case T_Q2_0: launch<T_Q2_0, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_IQ4_NL: launch<T_IQ4_NL, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_IQ3_XXS: launch<T_IQ3_XXS, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_IQ3_S: launch<T_IQ3_S, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_IQ4_XS: launch<T_IQ4_XS, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_Q4_K: launch<T_Q4_K, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_Q5_K: launch<T_Q5_K, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_Q6_K: launch<T_Q6_K, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_Q5_1: launch<T_Q5_1, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                default: launch<T_Q8_0, false, 2048, 512>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
            }
        } else {
            switch (g.d_type) {
                case T_Q2_0: launch<T_Q2_0, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_Q5_1: launch<T_Q5_1, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                case T_Q8_0: launch<T_Q8_0, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
                default: launch<T_IQ4_NL, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s, tf, row_w); break;
            }
        }
    };
    if (ww_gu < 0) {
        run_gu(4, occ4_gu, 1);
        run_gu(ww_gu == -2 ? 2 : 1, ww_gu == -2 ? occ2_gu : occ1_gu, 2);
    } else {
        run_gu(ww_gu, ww_gu == 1 ? occ1_gu : ww_gu == 2 ? occ2_gu : occ4_gu, 0);
    }
    if (ww_d < 0) {
        run_d(4, occ4_d, 1);
        run_d(ww_d == -2 ? 2 : 1, ww_d == -2 ? occ2_d : occ1_d, 2);
    } else {
        run_d(ww_d, ww_d == 1 ? occ1_d : ww_d == 2 ? occ2_d : occ4_d, 0);
    }
    ck(cudaGetLastError(), "experts_native");
}

}  // namespace strata::prefill::fused
