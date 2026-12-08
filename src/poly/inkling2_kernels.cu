// src/poly/inkling2_kernels.cu - Inkling 2's kernels (inkling2_kernels.hpp).
//
// Includes:
//   - Ampere+ (sm_80+) FlashAttention-2 (ink_flash_kernel) supporting kF16, kQ8, kQ4 caches, ring buffers, and fused gate
//   - Parallel Split-K Attention (ink_score_kernel / ink_softmax_kernel / ink_value_kernel / ink_join_kernel) for decode,
//     non-Ampere NVIDIA (sm_75 TU117), and AMD HIP (gfx1033), supporting kF16, kQ8, kQ4, ring, graph `at`, and fused gate
//   - Reference score_kernel + pv_kernel behind STRATA_INK_REF_ATTN=1 for unit-test parity checks
//   - Fused mix_norm (+ Q8_1), ctrl_down_bf16 / ctrl_gate_bf16, conv_add, qkv_post (CUDA; separate on HIP), situ + Q8_1
//   - Hardware FP16/BF16 DSpark kernels with ring, graph `at`, Split-K dflash_attend, and device-side prev_dev
#include "inkling2_kernels.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly::ink {
namespace {

constexpr int kNcMax = 8;   // the convolution's taps a kernel holds in registers; load() refuses more
constexpr int kQueriesMax = 4;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline unsigned blocks_for(size_t n, int per) { return (unsigned) ((n + per - 1) / per); }

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

// -inf by its bits: MSVC's INFINITY is a double constant that nvcc warns does not fit a float
__device__ __forceinline__ float neg_inf() { return __int_as_float((int) 0xff800000u); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// A block's sum (or max), given to every thread.  part: 32 floats of shared memory, free between calls.
__device__ float block_sum(float v, float* part) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    return warp_sum(lane < nw ? part[lane] : 0.f);
}

__device__ float block_max(float v, float* part) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) part[warp] = v;
    __syncthreads();
    return warp_max(lane < nw ? part[lane] : neg_inf());
}

struct Q81Blk {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Blk) == 36, "q8_1 block");

__device__ __forceinline__ void q8_put_ink(Q81Blk* y, size_t idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
#if !defined(__HIPCC__)
    const float d = strata::kernels::q8_1_finite(__fdividef(amax, 127.0f));
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fminf(fmaxf(roundf(__fdividef(xi, d)), -127.0f), 127.0f);
#else
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
#endif
    const size_t blk = idx >> 5;
    const int lane = (int) (idx & 31);
    y[blk].qs[lane] = q;
    if (lane == 0) y[blk].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ float bf16_val(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }

__global__ void norm_rows_kernel(const float* x, int xs, const float* __restrict__ w, float* y, int ys, int n,
                                 float eps) {
    __shared__ float part[32];
    const float* xr = x + (size_t) blockIdx.x * xs;
    float* yr = y + (size_t) blockIdx.x * ys;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = block_sum(ss, part);   // every read of xr is done before any write: in place is safe
    const float r = 1.0f / sqrtf(ss / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = w ? xr[i] * r * w[i] : xr[i] * r;
}

// One token a block.  Each thread adds up, over its share of the width, every state's sum of squares and every
// (query, state) dot product; the block sums them, and each thread then has the weights it needs for its outputs.
__global__ void mix_kernel(MixStates s, const float* __restrict__ queries, int nq, float* out, int n) {
    __shared__ float part[32];
    const int t = blockIdx.x, ns = s.n;
    float ss[kMixMax], d[kQueriesMax][kMixMax];
#pragma unroll
    for (int k = 0; k < kMixMax; ++k) {
        ss[k] = 0.f;
#pragma unroll
        for (int q = 0; q < kQueriesMax; ++q) d[q][k] = 0.f;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float qv[kQueriesMax];
#pragma unroll
        for (int q = 0; q < kQueriesMax; ++q) qv[q] = q < nq ? queries[(size_t) q * n + i] : 0.f;
#pragma unroll
        for (int k = 0; k < kMixMax; ++k) {
            if (k >= ns) break;
            const float x = s.p[k][(size_t) t * s.stride[k] + i];
            ss[k] += x * x;
#pragma unroll
            for (int q = 0; q < kQueriesMax; ++q) d[q][k] += x * qv[q];
        }
    }
    float rs[kMixMax], w[kQueriesMax][kMixMax];
#pragma unroll
    for (int k = 0; k < kMixMax; ++k) {
        if (k >= ns) break;
        rs[k] = 1.0f / sqrtf(block_sum(ss[k], part) / float(n) + 1e-6f);
#pragma unroll
        for (int q = 0; q < kQueriesMax; ++q)
            if (q < nq) d[q][k] = block_sum(d[q][k], part);
    }
    const float inv = 1.0f / sqrtf(float(n));
#pragma unroll
    for (int q = 0; q < kQueriesMax; ++q) {
        if (q >= nq) break;
        float mx = neg_inf();
#pragma unroll
        for (int k = 0; k < kMixMax; ++k) {
            if (k >= ns) break;
            w[q][k] = d[q][k] * rs[k] * inv;
            mx = fmaxf(mx, w[q][k]);
        }
        float z = 0.f;
#pragma unroll
        for (int k = 0; k < kMixMax; ++k) {
            if (k >= ns) break;
            w[q][k] = expf(w[q][k] - mx);
            z += w[q][k];
        }
#pragma unroll
        for (int k = 0; k < kMixMax; ++k) {
            if (k >= ns) break;
            w[q][k] = w[q][k] / z * rs[k];
        }
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float x[kMixMax];
#pragma unroll
        for (int k = 0; k < kMixMax; ++k) x[k] = k < ns ? s.p[k][(size_t) t * s.stride[k] + i] : 0.f;
#pragma unroll
        for (int q = 0; q < kQueriesMax; ++q) {
            if (q >= nq) break;
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < kMixMax; ++k)
                if (k < ns) o += w[q][k] * x[k];
            out[((size_t) t * nq + q) * n + i] = o;
        }
    }
}

// Fused mix (nq == 1) + RMS norm + optional Q8_1 quantization (no intermediate VRAM write/read when n <= 10 * 256).
constexpr int kMixNormHeld = 10;
__global__ void mix_norm_kernel(MixStates s, const float* __restrict__ query, const float* __restrict__ norm_w,
                                float* __restrict__ norm_out, Q81Blk* __restrict__ q8, int n, float eps) {
    __shared__ float part[32];
    const int t = blockIdx.x, ns = s.n;
    float ss[kMixMax], d[kMixMax];
#pragma unroll
    for (int k = 0; k < kMixMax; ++k) ss[k] = 0.f, d[k] = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float qv = query[i];
#pragma unroll
        for (int k = 0; k < kMixMax; ++k) {
            if (k >= ns) break;
            const float x = s.p[k][(size_t) t * s.stride[k] + i];
            ss[k] += x * x;
            d[k] += x * qv;
        }
    }
    float rs[kMixMax], w[kMixMax];
#pragma unroll
    for (int k = 0; k < kMixMax; ++k) {
        if (k >= ns) break;
        rs[k] = 1.0f / sqrtf(block_sum(ss[k], part) / float(n) + 1e-6f);
        d[k] = block_sum(d[k], part);
    }
    const float inv = 1.0f / sqrtf(float(n));
    float mx = neg_inf();
#pragma unroll
    for (int k = 0; k < kMixMax; ++k) {
        if (k >= ns) break;
        w[k] = d[k] * rs[k] * inv;
        mx = fmaxf(mx, w[k]);
    }
    float z = 0.f;
#pragma unroll
    for (int k = 0; k < kMixMax; ++k) {
        if (k >= ns) break;
        w[k] = expf(w[k] - mx);
        z += w[k];
    }
#pragma unroll
    for (int k = 0; k < kMixMax; ++k) {
        if (k >= ns) break;
        w[k] = w[k] / z * rs[k];
    }
    float* yr = norm_out + (size_t) t * n;
    if (n <= kMixNormHeld * (int) blockDim.x) {
        float mv[kMixNormHeld];
        float mss = 0.f;
#pragma unroll
        for (int h = 0; h < kMixNormHeld; ++h) {
            const int i = threadIdx.x + h * (int) blockDim.x;
            if (i < n) {
                float o = 0.f;
#pragma unroll
                for (int k = 0; k < kMixMax; ++k)
                    if (k < ns) o += w[k] * s.p[k][(size_t) t * s.stride[k] + i];
                mv[h] = o;
                mss += o * o;
            }
        }
        mss = block_sum(mss, part);
        const float r = 1.0f / sqrtf(mss / float(n) + eps);
#pragma unroll
        for (int h = 0; h < kMixNormHeld; ++h) {
            const int i = threadIdx.x + h * (int) blockDim.x;
            if (i < n) {
                const float y = norm_w ? mv[h] * r * norm_w[i] : mv[h] * r;
                yr[i] = y;
                if (q8) q8_put_ink(q8, (size_t) t * n + i, y);
            }
        }
    } else {
        float mss = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < kMixMax; ++k)
                if (k < ns) o += w[k] * s.p[k][(size_t) t * s.stride[k] + i];
            yr[i] = o;
            mss += o * o;
        }
        mss = block_sum(mss, part);
        const float r = 1.0f / sqrtf(mss / float(n) + eps);
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float y = norm_w ? yr[i] * r * norm_w[i] : yr[i] * r;
            yr[i] = y;
            if (q8) q8_put_ink(q8, (size_t) t * n + i, y);
        }
    }
}

__global__ void control_kernel(float* cur, int cs_, const float* msg, int ms, const float* gain, const float* forget,
                               int n, int rows) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t) n * rows) return;
    const size_t t = j / n, i = j % n;
    float& c = cur[t * cs_ + i];
    const float g = tanhf(gain[j]), f = tanhf(forget[j]);
    c = c - f * c + g * msg[t * ms + i];
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) u = (u >> 16) | 64u;
    else u = (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
    return (uint16_t) u;
}

template <bool OUT_BF16>
__global__ void norm_cat_pair_kernel(const float* __restrict__ x, int xs, const float* __restrict__ msg, int ms,
                                     void* __restrict__ cat_out, int n, float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x, side = (int) blockIdx.y;
    const float* xr = side == 0 ? (x + (size_t) t * xs) : (msg + (size_t) t * ms);
    const bool vec4 = OUT_BF16 && ((n & 3) == 0) && (((uintptr_t) xr & 15u) == 0);
    float ss = 0.f;
    if (vec4) {
        const int n4 = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    }
    ss = block_sum(ss, part);
    const float r = 1.0f / sqrtf(ss / float(n) + eps);
    if constexpr (OUT_BF16) {
        uint16_t* yr = reinterpret_cast<uint16_t*>(cat_out) + (size_t) t * (2 * n) + (size_t) side * n;
        if (vec4 && (((uintptr_t) yr & 7u) == 0)) {
            const int n4 = n >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(xr);
            uint2* y2 = reinterpret_cast<uint2*>(yr);
            for (int i = threadIdx.x; i < n4; i += blockDim.x) {
                const float4 v = x4[i];
                const uint32_t b0 = f32_to_bf16_rne(v.x * r);
                const uint32_t b1 = f32_to_bf16_rne(v.y * r);
                const uint32_t b2 = f32_to_bf16_rne(v.z * r);
                const uint32_t b3 = f32_to_bf16_rne(v.w * r);
                y2[i] = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
            }
        } else {
            for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = f32_to_bf16_rne(xr[i] * r);
        }
    } else {
        float* yr = reinterpret_cast<float*>(cat_out) + (size_t) t * (2 * n) + (size_t) side * n;
        for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r;
    }
}

__global__ void control_apply_norm_kernel(const float* __restrict__ cur, int cs_, const float* __restrict__ msg, int ms,
                                          const float* __restrict__ gain, const float* __restrict__ forget,
                                          const float* __restrict__ norm_w, float* __restrict__ out, int os, int n,
                                          float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    const float* cr = cur + (size_t) t * cs_;
    const float* mr = msg + (size_t) t * ms;
    const float* gr = gain + (size_t) t * n;
    const float* fr = forget + (size_t) t * n;
    float* yr = out + (size_t) t * os;
    const bool vec4 = ((n & 3) == 0) &&
                      ((((uintptr_t) cr | (uintptr_t) mr | (uintptr_t) gr | (uintptr_t) fr | (uintptr_t) yr |
                         (uintptr_t) norm_w) & 15u) == 0);
    if (vec4 && (n >> 2) <= kMixNormHeld * (int) blockDim.x) {
        const int n4 = n >> 2;
        const float4* c4 = reinterpret_cast<const float4*>(cr);
        const float4* m4 = reinterpret_cast<const float4*>(mr);
        const float4* g4 = reinterpret_cast<const float4*>(gr);
        const float4* f4 = reinterpret_cast<const float4*>(fr);
        const float4* w4 = reinterpret_cast<const float4*>(norm_w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        float4 cv[kMixNormHeld];
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < kMixNormHeld; ++h) {
            const int i = threadIdx.x + h * (int) blockDim.x;
            if (i < n4) {
                const float4 c0 = c4[i], mv = m4[i], gv = g4[i], fv = f4[i];
                float4 c;
                c.x = c0.x - tanhf(fv.x) * c0.x + tanhf(gv.x) * mv.x;
                c.y = c0.y - tanhf(fv.y) * c0.y + tanhf(gv.y) * mv.y;
                c.z = c0.z - tanhf(fv.z) * c0.z + tanhf(gv.z) * mv.z;
                c.w = c0.w - tanhf(fv.w) * c0.w + tanhf(gv.w) * mv.w;
                cv[h] = c;
                ss += c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w;
            }
        }
        ss = block_sum(ss, part);
        const float r = 1.0f / sqrtf(ss / float(n) + eps);
#pragma unroll
        for (int h = 0; h < kMixNormHeld; ++h) {
            const int i = threadIdx.x + h * (int) blockDim.x;
            if (i < n4) {
                const float4 c = cv[h];
                if (w4) {
                    const float4 wv = w4[i];
                    y4[i] = make_float4(c.x * r * wv.x, c.y * r * wv.y, c.z * r * wv.z, c.w * r * wv.w);
                } else {
                    y4[i] = make_float4(c.x * r, c.y * r, c.z * r, c.w * r);
                }
            }
        }
    } else if (n <= kMixNormHeld * (int) blockDim.x) {
        float cv[kMixNormHeld];
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < kMixNormHeld; ++h) {
            const int i = threadIdx.x + h * (int) blockDim.x;
            if (i < n) {
                const float c0 = cr[i];
                const float g = tanhf(gr[i]), f = tanhf(fr[i]);
                const float c = c0 - f * c0 + g * mr[i];
                cv[h] = c;
                ss += c * c;
            }
        }
        ss = block_sum(ss, part);
        const float r = 1.0f / sqrtf(ss / float(n) + eps);
#pragma unroll
        for (int h = 0; h < kMixNormHeld; ++h) {
            const int i = threadIdx.x + h * (int) blockDim.x;
            if (i < n) yr[i] = norm_w ? cv[h] * r * norm_w[i] : cv[h] * r;
        }
    } else {
        float ss = 0.f;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float c0 = cr[i];
            const float g = tanhf(gr[i]), f = tanhf(fr[i]);
            const float c = c0 - f * c0 + g * mr[i];
            yr[i] = c;
            ss += c * c;
        }
        ss = block_sum(ss, part);
        const float r = 1.0f / sqrtf(ss / float(n) + eps);
        for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = norm_w ? yr[i] * r * norm_w[i] : yr[i] * r;
    }
}

// Fused norm(cur) | norm(msg) + BF16 ctrl_down matvec for up to 3 controllers and COLS (1..8) rows.
// Reads each BF16 down weight ONCE across all COLS rows in registers.
template <int COLS>
__global__ void ctrl_down_bf16_kernel(CtrlDownSet d, int n_embd, int rank, int r0) {
    __shared__ float part[32];
    __shared__ float ia[COLS], ib[COLS];
    const int j = blockIdx.x / rank, o = blockIdx.x % rank;
    const float* cur_base = d.cur[j] + (size_t) r0 * d.cur_stride[j];
    const float* msg_base = d.msg[j] + (size_t) r0 * d.msg_stride[j];
    const int cs_ = d.cur_stride[j], ms = d.msg_stride[j];
    const bool vec4 = ((n_embd & 3) == 0) && ((cs_ & 3) == 0) && ((ms & 3) == 0) &&
                      ((((uintptr_t) cur_base | (uintptr_t) msg_base) & 15u) == 0);
    float sa[COLS], sb[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) sa[c] = 0.f, sb[c] = 0.f;
    if (vec4) {
        const int n4 = n_embd >> 2, cs4 = cs_ >> 2, ms4 = ms >> 2;
        const float4* cur4 = reinterpret_cast<const float4*>(cur_base);
        const float4* msg4 = reinterpret_cast<const float4*>(msg_base);
        for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float4 cv = cur4[(size_t) c * cs4 + i4];
                const float4 mv = msg4[(size_t) c * ms4 + i4];
                sa[c] += cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
                sb[c] += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
            }
        }
    } else {
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float cv = cur_base[(size_t) c * cs_ + i];
                const float mv = msg_base[(size_t) c * ms + i];
                sa[c] += cv * cv;
                sb[c] += mv * mv;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const float ta = block_sum(sa[c], part);
        const float tb = block_sum(sb[c], part);
        if (threadIdx.x == 0) {
            ia[c] = 1.0f / sqrtf(ta / (float) n_embd + 1e-6f);
            ib[c] = 1.0f / sqrtf(tb / (float) n_embd + 1e-6f);
        }
    }
    __syncthreads();
    const uint16_t* wl = d.w[j] + (size_t) o * (2 * n_embd);
    const uint16_t* wr = wl + n_embd;
    float acc[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) acc[c] = 0.f;
    if (vec4 && ((((uintptr_t) wl | (uintptr_t) wr) & 7u) == 0)) {
        const int n4 = n_embd >> 2, cs4 = cs_ >> 2, ms4 = ms >> 2;
        const float4* cur4 = reinterpret_cast<const float4*>(cur_base);
        const float4* msg4 = reinterpret_cast<const float4*>(msg_base);
        const uint2* wl4 = reinterpret_cast<const uint2*>(wl);
        const uint2* wr4 = reinterpret_cast<const uint2*>(wr);
        for (int i4 = threadIdx.x; i4 < n4; i4 += blockDim.x) {
            const uint2 l2 = wl4[i4], r2 = wr4[i4];
            const float l0 = bf16_val((uint16_t) (l2.x & 0xFFFFu)), l1 = bf16_val((uint16_t) (l2.x >> 16));
            const float l2v = bf16_val((uint16_t) (l2.y & 0xFFFFu)), l3 = bf16_val((uint16_t) (l2.y >> 16));
            const float r0v = bf16_val((uint16_t) (r2.x & 0xFFFFu)), r1 = bf16_val((uint16_t) (r2.x >> 16));
            const float r2v = bf16_val((uint16_t) (r2.y & 0xFFFFu)), r3 = bf16_val((uint16_t) (r2.y >> 16));
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float4 cv = cur4[(size_t) c * cs4 + i4];
                const float4 mv = msg4[(size_t) c * ms4 + i4];
                const float a = ia[c], b = ib[c];
                acc[c] = fmaf(l0, cv.x * a, acc[c]);
                acc[c] = fmaf(r0v, mv.x * b, acc[c]);
                acc[c] = fmaf(l1, cv.y * a, acc[c]);
                acc[c] = fmaf(r1, mv.y * b, acc[c]);
                acc[c] = fmaf(l2v, cv.z * a, acc[c]);
                acc[c] = fmaf(r2v, mv.z * b, acc[c]);
                acc[c] = fmaf(l3, cv.w * a, acc[c]);
                acc[c] = fmaf(r3, mv.w * b, acc[c]);
            }
        }
    } else {
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
            const float w0 = bf16_val(wl[i]), w1 = bf16_val(wr[i]);
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                acc[c] = fmaf(w0, cur_base[(size_t) c * cs_ + i] * ia[c], acc[c]);
                acc[c] = fmaf(w1, msg_base[(size_t) c * ms + i] * ib[c], acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const float sum = block_sum(acc[c], part);
        if (threadIdx.x == 0) d.ch[j][(size_t) (r0 + c) * rank + o] = sum;
    }
}

// Fused BF16 ctrl_gain + ctrl_forget matvecs + control_apply for up to 3 controllers and COLS (1..8) rows.
// A warp handles one output dim i, loading gain/forget weights ONCE across all COLS rows.
template <int COLS>
__global__ void ctrl_gate_bf16_kernel(CtrlGateSet g, int n_embd, int rank, int r0) {
    const int i = (int) blockIdx.x * 8 + (int) (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= n_embd) return;
    for (int j = 0; j < g.count; ++j) {
        const uint16_t* gr = g.gw[j] + (size_t) i * rank;
        const uint16_t* fr = g.fw[j] + (size_t) i * rank;
        const float* ch_base = g.ch[j] + (size_t) r0 * rank;
        float ga[COLS], fa[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) ga[c] = 0.f, fa[c] = 0.f;
        for (int k = lane; k < rank; k += 32) {
            const float wg = bf16_val(gr[k]), wf = bf16_val(fr[k]);
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float x = ch_base[(size_t) c * rank + k];
                ga[c] = fmaf(wg, x, ga[c]);
                fa[c] = fmaf(wf, x, fa[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float gv = warp_sum(ga[c]), fv = warp_sum(fa[c]);
            if (lane == 0) {
                float& cur = g.cur[j][(size_t) (r0 + c) * g.cur_stride[j] + i];
                const float mv = g.msg[j][(size_t) (r0 + c) * g.msg_stride[j] + i];
                cur = cur - tanhf(fv) * cur + tanhf(gv) * mv;
            }
        }
    }
}

// A thread a channel, the tokens in order: each output reads the inputs before it, which the thread keeps.
__global__ void conv_kernel(float* x, int ch, const float* __restrict__ w, const float* __restrict__ dyn, int per,
                            int heads, float* hist, int hs, int nc, int rows, float sc,
                            float* snap, size_t snap_stride, unsigned snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float win[kNcMax], wk[kNcMax];   // win: the nc - 1 inputs before the current one, the oldest first
#pragma unroll
    for (int k = 0; k < kNcMax; ++k) {
        win[k] = k < nc - 1 ? hist[(size_t) k * hs + c] : 0.f;
        wk[k] = k < nc ? w[(size_t) c * nc + k] : 0.f;
    }
    const int h = dyn ? c / per : 0;
    for (int t = 0; t < rows; ++t) {
        const float cur = x[(size_t) t * ch + c];
        float o = 0.f;
#pragma unroll
        for (int k = 0; k < kNcMax; ++k)
            if (k < nc - 1) o += win[k] * wk[k];
        o += cur * wk[nc - 1];
        if (dyn) {
            const float* dt = dyn + (size_t) t * heads * nc + (size_t) h * nc;
            o += dt[0] * cur;   // lag 0 is the current input, lag l the l-th before it
#pragma unroll
            for (int l = 1; l < kNcMax; ++l)
                if (l < nc) o += dt[l] * win[nc - 1 - l];
        }
        x[(size_t) t * ch + c] = (cur + o) * sc;
#pragma unroll
        for (int k = 0; k + 1 < kNcMax; ++k)
            if (k < nc - 2) win[k] = win[k + 1];
        if (nc >= 2) win[nc - 2] = cur;
        if (snap && t < 32 && ((snaps >> t) & 1u)) {
            const unsigned slot = (unsigned) __popc(snaps & ((1u << t) - 1u));
            float* dst = snap + (size_t) slot * snap_stride;
#pragma unroll
            for (int k = 0; k < kNcMax; ++k)
                if (k < nc - 1) dst[(size_t) k * hs + c] = win[k];
        }
    }
#pragma unroll
    for (int k = 0; k < kNcMax; ++k)
        if (k < nc - 1) hist[(size_t) k * hs + c] = win[k];
}

__global__ void conv_add_kernel(const float* __restrict__ x, int ch, const float* __restrict__ w, float* hist,
                                int hs, int nc, float sc, float* cur, float* save, int mode) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    float win[kNcMax];
#pragma unroll
    for (int k = 0; k < kNcMax; ++k) win[k] = k < nc - 1 ? hist[(size_t) k * hs + c] : 0.f;
    const float xv = x[c];
    float o = 0.f;
#pragma unroll
    for (int k = 0; k < kNcMax; ++k)
        if (k < nc - 1) o += win[k] * w[(size_t) c * nc + k];
    o += xv * w[(size_t) c * nc + nc - 1];
    const float y = (xv + o) * sc;
#pragma unroll
    for (int k = 0; k + 1 < kNcMax; ++k)
        if (k < nc - 2) win[k] = win[k + 1];
    if (nc >= 2) win[nc - 2] = xv;
#pragma unroll
    for (int k = 0; k < kNcMax; ++k)
        if (k < nc - 1) hist[(size_t) k * hs + c] = win[k];
    if (mode == 0) {
        cur[c] += y;
    } else {
        if (save) save[c] = cur[c];
        cur[c] = y;
    }
}

constexpr int kConvTile = 16;

// 2D-parallel multi-token post-attention / post-FFN conv + residual stream update (read-only x and hist; zero race).
__global__ void conv_add_batch_kernel(const float* __restrict__ x, int ch, const float* __restrict__ w,
                                      const float* __restrict__ hist, int hs, int nc, int rows, float sc,
                                      float* __restrict__ cur, int cur_stride, float* __restrict__ save,
                                      int save_stride, int mode) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c >= ch) return;
    const int t0 = (int) blockIdx.y * kConvTile;
    const int t1 = min(rows, t0 + kConvTile);
    float win[kNcMax], wk[kNcMax];
#pragma unroll
    for (int k = 0; k < kNcMax; ++k) {
        wk[k] = k < nc ? w[(size_t) c * nc + k] : 0.f;
        if (k < nc - 1) {
            const int st = t0 - (nc - 1) + k;
            win[k] = st < 0 ? hist[(size_t) (nc - 1 + st) * hs + c] : x[(size_t) st * ch + c];
        } else {
            win[k] = 0.f;
        }
    }
    for (int t = t0; t < t1; ++t) {
        const float xv = x[(size_t) t * ch + c];
        float o = 0.f;
#pragma unroll
        for (int k = 0; k < kNcMax; ++k)
            if (k < nc - 1) o += win[k] * wk[k];
        o += xv * wk[nc - 1];
        const float y = (xv + o) * sc;
#pragma unroll
        for (int k = 0; k + 1 < kNcMax; ++k)
            if (k < nc - 2) win[k] = win[k + 1];
        if (nc >= 2) win[nc - 2] = xv;
        const size_t cidx = (size_t) t * cur_stride + c;
        if (mode == 0) {
            cur[cidx] += y;
        } else {
            if (save) save[(size_t) t * save_stride + c] = cur[cidx];
            cur[cidx] = y;
        }
    }
}

__global__ void conv_hist_update_kernel(const float* __restrict__ x, int ch, float* __restrict__ hist, int hs, int nc,
                                        int rows, float* __restrict__ snap, size_t snap_stride, unsigned snaps) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c >= ch) return;
    if (snap && snaps) {
        unsigned mask = snaps;
        unsigned slot = 0;
        while (mask) {
            const int t = __ffs((int) mask) - 1;
            mask &= mask - 1u;
            if (t < rows) {
                float* dst = snap + (size_t) slot * snap_stride;
#pragma unroll
                for (int k = 0; k < kNcMax; ++k) {
                    if (k < nc - 1) {
                        const int st = (t + 1) - (nc - 1) + k;
                        dst[(size_t) k * hs + c] = st < 0 ? hist[(size_t) (nc - 1 + st) * hs + c] : x[(size_t) st * ch + c];
                    }
                }
            }
            ++slot;
        }
    }
    float nw[kNcMax];
#pragma unroll
    for (int k = 0; k < kNcMax; ++k) {
        if (k < nc - 1) {
            const int st = rows - (nc - 1) + k;
            nw[k] = st < 0 ? hist[(size_t) (nc - 1 + st) * hs + c] : x[(size_t) st * ch + c];
        }
    }
#pragma unroll
    for (int k = 0; k < kNcMax; ++k)
        if (k < nc - 1) hist[(size_t) k * hs + c] = nw[k];
}

// A warp a vector.
__global__ void clip_kernel(float* x, int dim, int heads, const float* __restrict__ scale, float thr) {
    const int v = blockIdx.x, h = v % heads, lane = threadIdx.x;
    float* p = x + (size_t) v * dim;
    float ss = 0.f;
    for (int i = lane; i < dim; i += 32) {
        const float a = scale ? p[i] * scale[(size_t) h * dim + i] : p[i];
        p[i] = a;
        ss += a * a;
    }
    ss = warp_sum(ss);
    const float f = fminf(fmaxf(thr / (sqrtf(ss) + 1e-6f), 0.f), 1.f);
    for (int i = lane; i < dim; i += 32) p[i] *= f;
}

__global__ void tau_kernel(float* x, int width, int rows, long long pos0, float floor_, float alpha,
                           const long long* __restrict__ at) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t) width * rows) return;
    const long long pos = at ? at[2 * (j / width)] : pos0 + (long long) (j / width);
    const float tau = 1.f + alpha * logf(fmaxf(1.f, (float) (pos + 1) / floor_));
    x[j] *= tau;
}

__global__ void gate_kernel(float* x, const float* g, size_t n) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) x[j] *= 1.f / (1.f + expf(-g[j]));
}

__global__ void add_rows_kernel(float* x, int xs, const float* a, int n, int rows) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t) n * rows) return;
    x[(j / n) * xs + j % n] += a[j];
}

__global__ void copy_rows_kernel(const float* x, int xs, float* y, int ys, int n, int rows) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t) n * rows) return;
    y[(j / n) * ys + j % n] = x[(j / n) * xs + j % n];
}

#if !defined(__HIPCC__)
// Fused single-token QKV post-projection kernel (CUDA only; HIP runs separate launches to avoid ROCm hang).
__device__ __forceinline__ void qkv_store_q4_block(const float* xr, uint8_t* cr, half* sc) {
    float amax = fabsf(xr[0]), mval = xr[0];
#pragma unroll
    for (int j = 1; j < 32; ++j) {
        const float a = fabsf(xr[j]), v = xr[j];
        if (a > amax || (a == amax && v > mval)) {
            amax = a;
            mval = v;
        }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    *sc = __float2half(d);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int lo = __float2int_rz(fmaf(xr[j], id, 8.5f)), hi = __float2int_rz(fmaf(xr[j + 16], id, 8.5f));
        cr[j] = (uint8_t) (min(max(lo, 0), 15) | (min(max(hi, 0), 15) << 4));
    }
}

template <int F>
__device__ __forceinline__ void qkv_store_side(const float* sh, int i, int dim, int h, int ch, int nb, long long row,
                                               void* code, uint16_t* scale) {
    if constexpr (F == kF16) {
        if (i < dim) ((__half*) code)[(size_t) row * ch + (size_t) h * dim + i] = __float2half(sh[i]);
    } else if constexpr (F == kQ8) {
        if (i < dim) {
            const float v = sh[i];
            const float amax = warp_max(fabsf(v));
            const float d = amax / 127.0f;
            const float id = d > 0.f ? 1.0f / d : 0.0f;
            float q = rintf(v * id);
            q = fminf(fmaxf(q, -127.0f), 127.0f);
            ((int8_t*) code)[(size_t) row * ch + (size_t) h * dim + i] = (int8_t) q;
            if ((i & 31) == 0)
                ((half*) scale)[(size_t) row * nb + ((size_t) h * dim + i) / 32] = __float2half(d);
        }
    } else {
        if (i < dim && (i & 31) == 0) {
            const size_t blk = ((size_t) h * dim + i) >> 5;
            qkv_store_q4_block(&sh[i], ((uint8_t*) code) + (size_t) row * (ch / 2) + blk * 16,
                               ((half*) scale) + (size_t) row * nb + blk);
        }
    }
}

template <int KF, int VF>
__global__ void qkv_post_kernel(QkvPost p, float ksc, float vsc) {
    __shared__ float part[32];
    __shared__ float sh[128];
    const long long pos = p.at ? p.at[0] : (long long) p.pos0;
    const float tau = p.full ? (1.f + p.log_alpha * logf(fmaxf(1.f, (float) (pos + 1) / p.log_floor))) : 1.f;
    const int i = (int) threadIdx.x;
    int b = (int) blockIdx.x;
    if (b < p.heads) {   // Q clip (+ optional tau)
        float* ptr = p.q + (size_t) b * p.dim;
        const float* sc = p.q_clip ? p.q_clip + (size_t) b * p.dim : nullptr;
        const float a = i < p.dim ? (sc ? ptr[i] * sc[i] : ptr[i]) : 0.f;
        const float ss = block_sum(a * a, part);
        const float f = fminf(fmaxf(p.qk_thr / (sqrtf(ss) + 1e-6f), 0.f), 1.f);
        if (i < p.dim) ptr[i] = (a * f) * tau;
        return;
    }
    b -= p.heads;
    if (b < 2 * p.kv_heads) {   // K or V: conv -> clip/rms -> store
        const bool is_v = b >= p.kv_heads;
        const int h = is_v ? b - p.kv_heads : b;
        const int ch = p.kv_heads * p.dim;
        float* vec = is_v ? p.v : p.k;
        float* hist = is_v ? p.v_hist : p.k_hist;
        const float* cw = is_v ? p.v_conv : p.k_conv;
        const float* dyn = is_v ? p.dv : p.dk;
        const float sc = is_v ? vsc : ksc;
        float y = 0.f;
        if (i < p.dim) {
            const int c = h * p.dim + i;
            const float cur = vec[c];
            float win[kNcMax];
#pragma unroll
            for (int k = 0; k < kNcMax; ++k) win[k] = k < p.nc - 1 ? hist[(size_t) k * p.hist_stride + c] : 0.f;
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < kNcMax; ++k)
                if (k < p.nc - 1) o += win[k] * cw[(size_t) c * p.nc + k];
            o += cur * cw[(size_t) c * p.nc + p.nc - 1];
            if (dyn) {
                const float* dt = dyn + (size_t) h * p.nc;
                o += dt[0] * cur;
#pragma unroll
                for (int l = 1; l < kNcMax; ++l)
                    if (l < p.nc) o += dt[l] * win[p.nc - 1 - l];
            }
            y = (cur + o) * sc;
#pragma unroll
            for (int k = 0; k + 1 < kNcMax; ++k)
                if (k < p.nc - 2) win[k] = win[k + 1];
            if (p.nc >= 2) win[p.nc - 2] = cur;
#pragma unroll
            for (int k = 0; k < kNcMax; ++k)
                if (k < p.nc - 1) hist[(size_t) k * p.hist_stride + c] = win[k];
        }
        const float ss = block_sum(y * y, part);
        const float f = is_v ? (1.0f / sqrtf(ss / (float) p.dim + p.rms_eps))
                             : fminf(fmaxf(p.qk_thr / (sqrtf(ss) + 1e-6f), 0.f), 1.f);
        const float outv = y * f;
        if (i < p.dim) {
            sh[i] = outv;
            vec[(size_t) h * p.dim + i] = outv;
        }
        __syncthreads();
        const long long row = p.ring > 0 ? pos % p.ring : pos;
        const int nb = ch >> 5;
        if (is_v) qkv_store_side<VF>(sh, i, p.dim, h, ch, nb, row, p.v_code, p.v_scale);
        else qkv_store_side<KF>(sh, i, p.dim, h, ch, nb, row, p.k_code, p.k_scale);
        return;
    }
    b -= 2 * p.kv_heads;   // R clip (+ optional tau)
    float* ptr = p.rr + (size_t) b * p.n_rel;
    const float* sc = p.rel_clip ? p.rel_clip + (size_t) b * p.n_rel : nullptr;
    const float a = i < p.n_rel ? (sc ? ptr[i] * sc[i] : ptr[i]) : 0.f;
    const float ss = block_sum(a * a, part);
    const float f = fminf(fmaxf(p.rel_thr / (sqrtf(ss) + 1e-6f), 0.f), 1.f);
    if (i < p.n_rel) ptr[i] = (a * f) * tau;
}

// 2D-parallel batched QKV post-projection kernel (rows > 1, CUDA):
// blockIdx.x = head slot (Q, K, V, R), blockIdx.y = token t in [0, rows).
// Reads p.k, p.v, p.k_hist, p.v_hist strictly read-only (zero race); followed by qkv_hist_update_kernel.
template <int KF, int VF>
__global__ void qkv_post_batch_kernel(QkvPost p, float ksc, float vsc) {
    __shared__ float part[32];
    __shared__ float sh[128];
    const int t = (int) blockIdx.y;
    const long long pos = p.at ? p.at[2 * t] : (long long) p.pos0 + t;
    const float tau = p.full ? (1.f + p.log_alpha * logf(fmaxf(1.f, (float) (pos + 1) / p.log_floor))) : 1.f;
    const int i = (int) threadIdx.x;
    int b = (int) blockIdx.x;
    if (b < p.heads) {   // Q clip (+ optional tau)
        float* ptr = p.q + ((size_t) t * p.heads + b) * p.dim;
        const float* sc = p.q_clip ? p.q_clip + (size_t) b * p.dim : nullptr;
        const float a = i < p.dim ? (sc ? ptr[i] * sc[i] : ptr[i]) : 0.f;
        const float ss = block_sum(a * a, part);
        const float f = fminf(fmaxf(p.qk_thr / (sqrtf(ss) + 1e-6f), 0.f), 1.f);
        if (i < p.dim) ptr[i] = (a * f) * tau;
        return;
    }
    b -= p.heads;
    if (b < 2 * p.kv_heads) {   // K or V: conv -> clip/rms -> store (k/v buffers stay unmodified for neighbor taps)
        const bool is_v = b >= p.kv_heads;
        const int h = is_v ? b - p.kv_heads : b;
        const int ch = p.kv_heads * p.dim;
        const float* vec = is_v ? p.v : p.k;
        const float* hist = is_v ? p.v_hist : p.k_hist;
        const float* cw = is_v ? p.v_conv : p.k_conv;
        const float* dyn = is_v ? p.dv : p.dk;
        const float sc = is_v ? vsc : ksc;
        float y = 0.f;
        if (i < p.dim) {
            const int c = h * p.dim + i;
            const float cur = vec[(size_t) t * ch + c];
            float win[kNcMax];
#pragma unroll
            for (int k = 0; k < kNcMax; ++k) {
                if (k < p.nc - 1) {
                    const int st = t - (p.nc - 1) + k;
                    win[k] = st < 0 ? hist[(size_t) (p.nc - 1 + st) * p.hist_stride + c] : vec[(size_t) st * ch + c];
                } else {
                    win[k] = 0.f;
                }
            }
            float o = 0.f;
#pragma unroll
            for (int k = 0; k < kNcMax; ++k)
                if (k < p.nc - 1) o += win[k] * cw[(size_t) c * p.nc + k];
            o += cur * cw[(size_t) c * p.nc + p.nc - 1];
            if (dyn) {
                const float* dt = dyn + ((size_t) t * p.kv_heads + h) * p.nc;
                o += dt[0] * cur;
#pragma unroll
                for (int l = 1; l < kNcMax; ++l)
                    if (l < p.nc) o += dt[l] * win[p.nc - 1 - l];
            }
            y = (cur + o) * sc;
        }
        const float ss = block_sum(y * y, part);
        const float f = is_v ? (1.0f / sqrtf(ss / (float) p.dim + p.rms_eps))
                             : fminf(fmaxf(p.qk_thr / (sqrtf(ss) + 1e-6f), 0.f), 1.f);
        const float outv = y * f;
        if (i < p.dim) sh[i] = outv;
        __syncthreads();
        if (p.ring > 0 && !p.at && t + p.ring < p.rows) return;
        const long long row = p.ring > 0 ? pos % p.ring : pos;
        const int nb = ch >> 5;
        if (is_v) qkv_store_side<VF>(sh, i, p.dim, h, ch, nb, row, p.v_code, p.v_scale);
        else qkv_store_side<KF>(sh, i, p.dim, h, ch, nb, row, p.k_code, p.k_scale);
        return;
    }
    b -= 2 * p.kv_heads;   // R clip (+ optional tau)
    float* ptr = p.rr + ((size_t) t * p.heads + b) * p.n_rel;
    const float* sc = p.rel_clip ? p.rel_clip + (size_t) b * p.n_rel : nullptr;
    const float a = i < p.n_rel ? (sc ? ptr[i] * sc[i] : ptr[i]) : 0.f;
    const float ss = block_sum(a * a, part);
    const float f = fminf(fmaxf(p.rel_thr / (sqrtf(ss) + 1e-6f), 0.f), 1.f);
    if (i < p.n_rel) ptr[i] = (a * f) * tau;
}

__global__ void qkv_hist_update_kernel(const float* __restrict__ k, const float* __restrict__ v, int ch,
                                       float* __restrict__ kh, float* __restrict__ vh, int hs, int nc, int rows,
                                       float* __restrict__ k_snap, float* __restrict__ v_snap, size_t snap_stride,
                                       unsigned snaps) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c >= ch) return;
    if (snaps && (k_snap || v_snap)) {
        unsigned mask = snaps;
        unsigned slot = 0;
        while (mask) {
            const int t = __ffs((int) mask) - 1;
            mask &= mask - 1u;
            if (t < rows) {
                float* kdst = k_snap ? k_snap + (size_t) slot * snap_stride : nullptr;
                float* vdst = v_snap ? v_snap + (size_t) slot * snap_stride : nullptr;
#pragma unroll
                for (int j = 0; j < kNcMax; ++j) {
                    if (j < nc - 1) {
                        const int st = (t + 1) - (nc - 1) + j;
                        if (kdst)
                            kdst[(size_t) j * hs + c] =
                                st < 0 ? kh[(size_t) (nc - 1 + st) * hs + c] : k[(size_t) st * ch + c];
                        if (vdst)
                            vdst[(size_t) j * hs + c] =
                                st < 0 ? vh[(size_t) (nc - 1 + st) * hs + c] : v[(size_t) st * ch + c];
                    }
                }
            }
            ++slot;
        }
    }
    float nk[kNcMax], nv[kNcMax];
#pragma unroll
    for (int j = 0; j < kNcMax; ++j) {
        if (j < nc - 1) {
            const int st = rows - (nc - 1) + j;
            nk[j] = st < 0 ? kh[(size_t) (nc - 1 + st) * hs + c] : k[(size_t) st * ch + c];
            nv[j] = st < 0 ? vh[(size_t) (nc - 1 + st) * hs + c] : v[(size_t) st * ch + c];
        }
    }
#pragma unroll
    for (int j = 0; j < kNcMax; ++j) {
        if (j < nc - 1) {
            kh[(size_t) j * hs + c] = nk[j];
            vh[(size_t) j * hs + c] = nv[j];
        }
    }
}
#endif

// ---- Reference attention kernels (STRATA_INK_REF_ATTN=1, or non-standard shapes) ----

template <int F>
__device__ __forceinline__ float kv_at(const void* __restrict__ code, const uint16_t* __restrict__ scale, long long row,
                                       int n, int idx) {
    if constexpr (F == kF16) {
        return __half2float(((const __half*) code)[(size_t) row * n + idx]);
    } else {
        const float d = __half2float(__ushort_as_half(scale[(size_t) row * (n / 32) + idx / 32]));
        if constexpr (F == kQ8) {
            return (float) ((const int8_t*) code)[(size_t) row * n + idx] * d;
        } else {
            const uint8_t b = ((const uint8_t*) code)[(size_t) row * (n / 2) + (size_t) (idx / 32) * 16 + (idx & 15)];
            return (float) (((idx & 31) < 16 ? (b & 15) : (b >> 4)) - 8) * d;
        }
    }
}

template <int KF>
__global__ void score_kernel(const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
                             const float* __restrict__ rb, int ext, const void* __restrict__ kc,
                             const uint16_t* __restrict__ ks, long long pos0, int t0, long long kbase, int nkeys,
                             int window, int ring, float* score, int heads, int kvh, int dim, int nrel, float scale,
                             const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    const int h = blockIdx.y, tc = blockIdx.z, t = t0 + tc;
    if (j >= nkeys) return;
    long long p = pos0 + t;
    if (at) {
        const long long first = at[2 * t0];
        kbase = window > 0 ? (first - window + 1 > 0 ? first - window + 1 : 0) : 0;
        p = at[2 * t];
        if (j >= at[2 * (t0 + (int) gridDim.z - 1)] + 1 - kbase) return;
    }
    const long long kp = kbase + j, d = p - kp;
    float* out = score + ((size_t) tc * heads + h) * nkeys + j;
    if (d < 0 || (window > 0 && d >= window)) {
        if (lane == 0) *out = neg_inf();
        return;
    }
    const long long crow = ring > 0 ? kp % ring : kp;
    const int hk = h / (heads / kvh);
    const float* qq = q + (size_t) t * heads * dim + (size_t) h * dim;
    float s = 0.f;
    for (int i = lane; i < dim; i += 32) s += qq[i] * kv_at<KF>(kc, ks, crow, kvh * dim, hk * dim + i);
    s = warp_sum(s);
    float b = 0.f;
    if (d < ext) {
        const float* rr = r + (size_t) t * heads * nrel + (size_t) h * nrel;
        const float* row = rb + (size_t) d * nrel;
        for (int i = lane; i < nrel; i += 32) b += rr[i] * row[i];
        b = warp_sum(b);
    }
    const float bias = __half2float(__float2half_rn(b - sink[(size_t) t * heads + h]));
    if (lane == 0) *out = s * scale + bias;
}

template <int VF>
__global__ void pv_kernel(float* score, int nkeys, long long kbase, const void* __restrict__ vc,
                          const uint16_t* __restrict__ vs, int heads, int kvh, int dim, float* out, int t0,
                          long long pos0, int window, int ring, const long long* __restrict__ at,
                          const float* __restrict__ gate) {
    __shared__ float part[32];
    const int h = blockIdx.x, tc = blockIdx.y, t = t0 + tc;
    float* sr = score + ((size_t) tc * heads + h) * nkeys;
    long long p = pos0 + t;
    if (at) {
        const long long first = at[2 * t0];
        kbase = window > 0 ? (first - window + 1 > 0 ? first - window + 1 : 0) : 0;
        p = at[2 * t];
    }
    const long long lo = window > 0 ? (p - window + 1 > kbase ? p - window + 1 : kbase) : kbase;
    const int jlo = (int) (lo - kbase), jhi = (int) (p - kbase);
    float m = 0.f;
    for (int j = jlo + threadIdx.x; j <= jhi; j += blockDim.x) m = fmaxf(m, sr[j]);
    m = block_max(m, part);
    float z = 0.f;
    for (int j = jlo + threadIdx.x; j <= jhi; j += blockDim.x) {
        const float e = expf(sr[j] - m);
        sr[j] = e;
        z += e;
    }
    z = block_sum(z, part) + expf(-m);
    const int hk = h / (heads / kvh);
    const int i = threadIdx.x;
    if (i >= dim) return;
    float acc = 0.f;
    for (int j = jlo; j <= jhi; ++j) {
        const long long crow = ring > 0 ? (kbase + j) % ring : (kbase + j);
        acc += sr[j] * kv_at<VF>(vc, vs, crow, kvh * dim, hk * dim + i);
    }
    const size_t idx = (size_t) t * heads * dim + (size_t) h * dim + i;
    float v = acc / z;
    if (gate) v *= 1.f / (1.f + expf(-gate[idx]));
    out[idx] = v;
}

// ---- Fast Split-K Attention (decode, sm_75 TU117, HIP gfx1033; supports kF16, kQ8, kQ4, ring, at, fused gate) ----

struct AttnArgs {
    const float* q;
    const float* r;
    const float* sink;
    const float* rel_bias;
    const void* kcode;
    const uint16_t* kscale;
    const void* vcode;
    const uint16_t* vscale;
    const float* gate;
    float* score;
    float* out;
    long long pos;
    const long long* at;
    int rows, window, ring, ext, n_head, n_kv, dim, n_rel;
    float scale;
};

constexpr int kAttnSoftThreads = 1024;
constexpr int kMaxPer = 4;
constexpr int kLaneHalves = 4;
constexpr int kScoreWarps = 8;
constexpr int kScoreKeys = 4;
constexpr int kScoreLanes = 32 / kScoreKeys;     // 8 lanes per key
constexpr int kScoreShares = 32 / kScoreLanes;   // 4 shares per lane
constexpr int kScoreSteps = 8;
constexpr int kValueKeys = 8;
#if defined(__HIPCC__)
constexpr size_t kValueShared = size_t(24) << 10;   // 2 workgroups/CU on RDNA2 64 KiB LDS
#else
constexpr size_t kValueShared = size_t(48) << 10;
#endif

static int value_warps(int n_head, int n_kv, int dim) {
    const int per = n_head / n_kv;
#if defined(__HIPCC__)
    const int cap = 16;
#else
    const int cap = 32;
#endif
    return std::max(1, (int) std::min<size_t>((size_t) cap, kValueShared / ((size_t) per * (size_t) dim * sizeof(float))));
}

template <int F>
__device__ __forceinline__ void lane_kv(const void* __restrict__ code, const uint16_t* __restrict__ scale,
                                        long long row, int n_kv, int dim, int g, int lane, int n, float* out) {
    const size_t at = (size_t) g * dim + (size_t) lane * n;
    if constexpr (F == kF16) {
        const __half2* p = reinterpret_cast<const __half2*>(
            reinterpret_cast<const __half*>(code) + (size_t) row * n_kv * dim + at);
#pragma unroll
        for (int c = 0; c < kLaneHalves / 2; ++c) {
            float2 f = make_float2(0.0f, 0.0f);
            if (2 * c < n) f = __half22float2(p[c]);
            out[2 * c] = f.x;
            out[2 * c + 1] = f.y;
        }
    } else if constexpr (F == kQ8) {
        const float d = __half2float(__ushort_as_half(scale[(size_t) row * (n_kv * dim / 32) + (at >> 5)]));
        const int8_t* p = reinterpret_cast<const int8_t*>(code) + (size_t) row * n_kv * dim + at;
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) out[c] = c < n ? (float) p[c] * d : 0.0f;
    } else {
        const float d = __half2float(__ushort_as_half(scale[(size_t) row * (n_kv * dim / 32) + (at >> 5)]));
        const size_t blk = at >> 5;
        const int off = (int) (at & 15), sh = (at & 16) ? 4 : 0;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(code) + (size_t) row * (n_kv * dim / 2) + blk * 16 + off;
        if (n == 4) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(p);
#pragma unroll
            for (int c = 0; c < 4; ++c) out[c] = (float) ((int) ((w >> (8 * c + sh)) & 15u) - 8) * d;
        } else {
#pragma unroll
            for (int c = 0; c < kLaneHalves; ++c)
                out[c] = c < n ? (float) ((int) ((p[c] >> sh) & 15u) - 8) * d : 0.0f;
        }
    }
}

template <int KF, int LH>
__global__ void __launch_bounds__(kScoreWarps * 32) ink_score_kernel(AttnArgs a, int t0, int nk_max, int steps) {
    __shared__ __align__(16) float qs[kMaxPer * 128];
    __shared__ float rs[kMaxPer * 32];
    __shared__ float sinks[kMaxPer];
    const int per = a.n_head / a.n_kv;
    const int tt = (int) blockIdx.x / a.n_kv, g = (int) blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int sub = lane % kScoreLanes, mine = lane / kScoreLanes;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    const int jb = (int) blockIdx.y * kScoreWarps * kScoreKeys * steps;
    if (jb >= nk) return;
    const size_t head0 = (size_t) t * a.n_head + (size_t) g * per;
    for (int i = tid; i < per * a.dim; i += (int) blockDim.x) qs[i] = a.q[head0 * a.dim + i];
    for (int i = tid; i < per * a.n_rel; i += (int) blockDim.x) rs[i] = a.r[head0 * a.n_rel + i];
    if (tid < per) sinks[tid] = a.sink[head0 + tid];
    __syncthreads();
    float rr[kMaxPer][kScoreShares];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
        for (int k = 0; k < kScoreShares; ++k) {
            const int vl = sub + kScoreLanes * k;
            rr[hp][k] = hp < per && vl < a.n_rel ? rs[hp * a.n_rel + vl] : 0.0f;
        }
    float* s = a.score + ((size_t) tt * a.n_head + (size_t) g * per) * nk_max;
    int j = jb + warp * kScoreKeys + mine;
    long long row = a.ring > 0 ? (lo + j) % a.ring : lo + j;
    for (int st = 0; st < steps; ++st) {
        const int jw = j - mine;
        if (jw >= nk) break;
        const bool here = j < nk;
        const long long dist = p - (lo + j);
        const bool far = p - (lo + jw + kScoreKeys - 1) >= a.ext;
        float kx[kScoreShares][kLaneHalves], rb[kScoreShares];
#pragma unroll
        for (int k = 0; k < kScoreShares; ++k) {
            const int vl = sub + kScoreLanes * k;
            if (here) {
                lane_kv<KF>(a.kcode, a.kscale, row, a.n_kv, a.dim, g, vl, LH, kx[k]);
            } else {
#pragma unroll
                for (int c = 0; c < kLaneHalves; ++c) kx[k][c] = 0.0f;
            }
            rb[k] = !far && here && vl < a.n_rel && dist < a.ext ? a.rel_bias[(size_t) dist * a.n_rel + vl] : 0.0f;
        }
#pragma unroll
        for (int hp = 0; hp < kMaxPer; ++hp) {
            if (hp < per) {
                float sh[kScoreShares], bh[kScoreShares];
#pragma unroll
                for (int k = 0; k < kScoreShares; ++k) {
                    const int vl = sub + kScoreLanes * k;
                    float q[kLaneHalves];
                    if constexpr (LH == 4) {
                        const float4 v = *reinterpret_cast<const float4*>(&qs[hp * a.dim + vl * 4]);
                        q[0] = v.x, q[1] = v.y, q[2] = v.z, q[3] = v.w;
                    } else {
#pragma unroll
                        for (int c = 0; c < kLaneHalves; ++c) q[c] = c < LH ? qs[hp * a.dim + vl * LH + c] : 0.0f;
                    }
                    float d = q[0] * kx[k][0];
#pragma unroll
                    for (int c = 1; c < LH; ++c) d = fmaf(q[c], kx[k][c], d);
                    sh[k] = d;
                    bh[k] = rb[k] * rr[hp][k];
                }
                float v = (sh[0] + sh[2]) + (sh[1] + sh[3]);
                float b = (bh[0] + bh[2]) + (bh[1] + bh[3]);
#pragma unroll
                for (int o = kScoreLanes / 2; o > 0; o >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, o, 32);
                    b += __shfl_xor_sync(0xffffffffu, b, o, 32);
                }
                if (sub == 0 && here) {
                    const float bias = __half2float(__float2half_rn(b - sinks[hp]));
                    s[(size_t) hp * nk_max + j] = v * a.scale + bias;
                }
            }
        }
        j += kScoreWarps * kScoreKeys;
        row += kScoreWarps * kScoreKeys;
        if (a.ring > 0)
            while (row >= a.ring) row -= a.ring;
    }
}

__global__ void ink_softmax_kernel(AttnArgs a, int t0, int nk_max, float* norm) {
    __shared__ float part[kAttnSoftThreads / 32];
    const int tt = (int) blockIdx.x / a.n_head, h = (int) blockIdx.x % a.n_head, t = t0 + tt, tid = (int) threadIdx.x;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    float* s = a.score + ((size_t) tt * a.n_head + h) * nk_max;
    float m = neg_inf();
    for (int j = tid; j < nk; j += (int) blockDim.x) m = fmaxf(m, s[j]);
    m = fmaxf(block_max(m, part), 0.0f);
    float sum = 0.0f;
    for (int j = tid; j < nk; j += (int) blockDim.x) {
        s[j] = expf(s[j] - m);
        sum += s[j];
    }
    sum = block_sum(sum, part);
    if (tid == 0) norm[blockIdx.x] = sum + expf(-m);
}

template <int VF, bool SINGLE_PART = false>
__global__ void __launch_bounds__(1024) ink_value_kernel(AttnArgs a, int t0, int nk_max, float* parts, int n_parts,
                                                         const float* __restrict__ norm) {
    extern __shared__ float sums[];
    const int per = a.n_head / a.n_kv, lh = a.dim / 32;
    const int tt = (int) blockIdx.x / a.n_kv, g = (int) blockIdx.x % a.n_kv, t = t0 + tt;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = (int) blockDim.x / 32;
    const long long p = a.at ? a.at[2 * t] : a.pos + t;
    const long long lo = a.window > 0 ? (p - a.window + 1 > 0 ? p - a.window + 1 : 0) : 0;
    const int nk = (int) (p - lo + 1);
    const int j0 = ((int) blockIdx.y * warps + warp) * kValueKeys;
    const int j1 = j0 + kValueKeys < nk ? j0 + kValueKeys : nk;
    const size_t head0 = (size_t) tt * a.n_head + (size_t) g * per;
    const float* s = a.score + head0 * nk_max;
    const int mine = j0 + lane % kValueKeys;
    const float weight = lane < per * kValueKeys && mine < nk ? s[(size_t) (lane / kValueKeys) * nk_max + mine] : 0.0f;
    float acc[kMaxPer][kLaneHalves];
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] = 0.0f;
    long long row = a.ring > 0 ? (lo + j0) % a.ring : lo + j0;
    float v[kValueKeys][kLaneHalves];
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1) {
            lane_kv<VF>(a.vcode, a.vscale, row, a.n_kv, a.dim, g, lane, lh, v[u]);
            if (++row == a.ring) row = 0;
        }
    }
#pragma unroll
    for (int u = 0; u < kValueKeys; ++u) {
        if (j0 + u < j1) {
#pragma unroll
            for (int hp = 0; hp < kMaxPer; ++hp) {
                if (hp < per) {
                    const float w = __shfl_sync(0xffffffffu, weight, hp * kValueKeys + u, 32);
#pragma unroll
                    for (int c = 0; c < kLaneHalves; ++c) acc[hp][c] = fmaf(w, v[u][c], acc[hp][c]);
                }
            }
        }
    }
#pragma unroll
    for (int hp = 0; hp < kMaxPer; ++hp)
#pragma unroll
        for (int c = 0; c < kLaneHalves; ++c)
            if (hp < per && c < lh) sums[((size_t) warp * per + hp) * a.dim + lane * lh + c] = acc[hp][c];
    __syncthreads();
    for (int e = tid; e < per * a.dim; e += (int) blockDim.x) {
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += sums[(size_t) w * per * a.dim + e];
        if constexpr (SINGLE_PART) {
            const int hp = e / a.dim, d = e % a.dim;
            const int h = g * per + hp;
            const float inv = 1.0f / norm[head0 + hp];
            const size_t at = ((size_t) t * a.n_head + h) * a.dim + d;
            float val = total * inv;
            if (a.gate) val *= 1.0f / (1.0f + expf(-a.gate[at]));
            a.out[at] = val;
        } else {
            parts[((head0 + e / a.dim) * n_parts + blockIdx.y) * a.dim + e % a.dim] = total;
        }
    }
}

__global__ void ink_join_kernel(AttnArgs a, int t0, const float* parts, int n_parts, const float* norm) {
    const int tt = (int) blockIdx.x / a.n_head, h = (int) blockIdx.x % a.n_head, t = t0 + tt;
    const float inv = 1.0f / norm[blockIdx.x];
    const float* pt = parts + (size_t) blockIdx.x * n_parts * a.dim;
    for (int i = (int) threadIdx.x; i < a.dim; i += (int) blockDim.x) {
        float total = 0.0f;
        for (int k = 0; k < n_parts; ++k) total += pt[(size_t) k * a.dim + i];
        const size_t at = ((size_t) t * a.n_head + h) * a.dim + i;
        float v = total * inv;
        if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at]));
        a.out[at] = v;
    }
}

static int score_steps(int rows, int nk_max) {
    static std::atomic<int> sms_cache[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return kScoreSteps;
    int sms = sms_cache[dev].load(std::memory_order_relaxed);
    if (sms == 0) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0)
            return kScoreSteps;
        sms_cache[dev].store(sms, std::memory_order_relaxed);
    }
    int steps = kScoreSteps;
    for (; steps > 1; steps /= 2) {
        const long long keys = (long long) kScoreWarps * kScoreKeys * steps;
        if ((long long) rows * ((nk_max + keys - 1) / keys) >= (long long) 2 * sms) break;
    }
    return steps;
}

// ---- Ampere+ (sm_80+) FlashAttention-2 for Inkling 2 prompt batches (kF16, kQ8, kQ4) ----

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define INK_FLASH_ARCH 1
#else
#define INK_FLASH_ARCH 0
#endif

#if INK_FLASH_ARCH
__device__ __forceinline__ void ink_mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ink_ldsm4(uint32_t* r, const __half* p, bool trans) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    if (trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t ink_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void ink_cp16(__half* dst, const __half* src, bool whole) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "r"(whole ? 16 : 0));
}

__device__ __forceinline__ void ink_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int ahead> __device__ __forceinline__ void ink_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ahead));
}

template <int F>
__device__ __forceinline__ void flash_load8(__half* dst, const void* code, const uint16_t* scale, long long crow,
                                            int n_kv, int g, int c, bool whole) {
    constexpr int DIM = 128;
    if constexpr (F == kF16) {
        const size_t at = whole ? ((size_t) crow * n_kv + g) * DIM + c : 0;
        ink_cp16(dst, reinterpret_cast<const __half*>(code) + at, whole);
    } else if constexpr (F == kQ8) {
        uint4 h4 = make_uint4(0, 0, 0, 0);
        if (whole) {
            const size_t at = (size_t) g * DIM + c;
            const __half2 d2 = __half2half2(__ushort_as_half(scale[(size_t) crow * (n_kv * DIM / 32) + (at >> 5)]));
            const uint2 q = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const int8_t*>(code) + (size_t) crow * n_kv * DIM + at);
            const auto unpack2 = [&](uint32_t w, uint32_t sel) -> uint32_t {
                uint32_t x = __byte_perm(w, 0x64646464u, sel);
                __half2 h = __hmul2(__hsub2(*reinterpret_cast<__half2*>(&x), __float2half2_rn(1152.0f)), d2);
                return *reinterpret_cast<uint32_t*>(&h);
            };
            const uint32_t w0 = q.x ^ 0x80808080u, w1 = q.y ^ 0x80808080u;
            h4 = make_uint4(unpack2(w0, 0x4140), unpack2(w0, 0x4342), unpack2(w1, 0x4140), unpack2(w1, 0x4342));
        }
        *reinterpret_cast<uint4*>(dst) = h4;
    } else {
        uint4 h4 = make_uint4(0, 0, 0, 0);
        if (whole) {
            const size_t at = (size_t) g * DIM + c;
            const size_t blk = at >> 5;
            const int off = (int) (at & 15), sh = (at & 16) ? 4 : 0;
            const float d = __half2float(__ushort_as_half(scale[(size_t) crow * (n_kv * DIM / 32) + blk]));
            const uint2 q = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const uint8_t*>(code) + (size_t) crow * (n_kv * DIM / 2) + blk * 16 + off);
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&q);
            h4 = make_uint4(ink_h2((float) ((int) ((b[0] >> sh) & 15u) - 8) * d,
                                   (float) ((int) ((b[1] >> sh) & 15u) - 8) * d),
                            ink_h2((float) ((int) ((b[2] >> sh) & 15u) - 8) * d,
                                   (float) ((int) ((b[3] >> sh) & 15u) - 8) * d),
                            ink_h2((float) ((int) ((b[4] >> sh) & 15u) - 8) * d,
                                   (float) ((int) ((b[5] >> sh) & 15u) - 8) * d),
                            ink_h2((float) ((int) ((b[6] >> sh) & 15u) - 8) * d,
                                   (float) ((int) ((b[7] >> sh) & 15u) - 8) * d));
        }
        *reinterpret_cast<uint4*>(dst) = h4;
    }
}
#endif

constexpr int kFlashKeys = 64, kFlashRow = 128 + 8, kFlashRel = 16;
constexpr size_t kFlashKv = size_t(4) * kFlashKeys * kFlashRow * sizeof(__half);
constexpr size_t flash_smem(int g, int tokens) {
    return kFlashKv + size_t(tokens) * g * kFlashRel * sizeof(float);
}

template <int KF, int VF, int G, int TOKENS>
__global__ void __launch_bounds__(TOKENS / 16 * G * 32, 1) ink_flash_kernel(AttnArgs a) {
#if INK_FLASH_ARCH
    constexpr int DIM = 128, KEYS = kFlashKeys, ROW = kFlashRow, NR = kFlashRel, THREADS = TOKENS / 16 * G * 32;
    extern __shared__ __align__(16) __half ink_flash_sm[];
    __half(*ks)[KEYS][ROW] = reinterpret_cast<__half(*)[KEYS][ROW]>(ink_flash_sm);
    __half(*vs)[KEYS][ROW] = reinterpret_cast<__half(*)[KEYS][ROW]>(ink_flash_sm + 2 * KEYS * ROW);
    float* rs = reinterpret_cast<float*>(ink_flash_sm + 4 * KEYS * ROW);
    const int g = (int) blockIdx.y, t0 = (int) blockIdx.x * TOKENS;
    const int lane = (int) threadIdx.x % 32, w = (int) threadIdx.x / 32;
    const int gid = lane / 4, tig = lane % 4, hg = w % G, sub = w / G, head = g * G + hg;
    const int tok[2] = {t0 + 16 * sub + gid, t0 + 16 * sub + gid + 8};
    for (int i = (int) threadIdx.x; i < TOKENS * G * NR; i += THREADS) {
        const int t = t0 + i / (G * NR);
        rs[i] = t < a.rows ? a.r[((size_t) t * a.n_head + g * G + i / NR % G) * NR + i % NR] : 0.0f;
    }
    uint32_t qa[8][4];
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                float2 x = make_float2(0.0f, 0.0f);
                if (tok[i] < a.rows)
                    x = *reinterpret_cast<const float2*>(a.q + ((size_t) tok[i] * a.n_head + head) * DIM + 16 * k +
                                                         8 * hi + 2 * tig);
                qa[k][i + 2 * hi] = ink_h2(x.x, x.y);
            }
    float sink[2];
    for (int i = 0; i < 2; ++i) sink[i] = tok[i] < a.rows ? a.sink[(size_t) tok[i] * a.n_head + head] : 0.0f;
    float o[16][4], m[2] = {neg_inf(), neg_inf()}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    const long long hi = a.pos + min(t0 + TOKENS, a.rows);
    const long long lo = a.window > 0 ? max(0LL, (long long) (a.pos + t0 - a.window + 1)) : 0;
    const auto fetch = [&](int buf, long long k0) {
        for (int i = (int) threadIdx.x; i < KEYS * DIM / 8; i += THREADS) {
            const int r = i / (DIM / 8), c = 8 * (i % (DIM / 8));
            const long long key = k0 + r;
            const bool whole = key >= lo && key < hi;
            const long long crow = whole ? (a.ring > 0 ? key % a.ring : key) : 0;
            flash_load8<KF>(&ks[buf][r][c], a.kcode, a.kscale, crow, a.n_kv, g, c, whole);
            flash_load8<VF>(&vs[buf][r][c], a.vcode, a.vscale, crow, a.n_kv, g, c, whole);
        }
        if constexpr (KF == kF16 || VF == kF16) ink_cp_commit();
    };
    const long long first = lo / KEYS * KEYS;
    fetch(0, first);
    int buf = 0;
    for (long long k0 = first; k0 < hi; k0 += KEYS, buf ^= 1) {
        __syncthreads();
        if (k0 + KEYS < hi) {
            fetch(buf ^ 1, k0 + KEYS);
            if constexpr (KF == kF16 || VF == kF16) ink_cp_wait<1>();
        } else {
            if constexpr (KF == kF16 || VF == kF16) ink_cp_wait<0>();
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
                uint32_t b[4];
                ink_ldsm4(b, &ks[buf][8 * n + lane % 8][16 * k + 8 * (lane / 8)], false);
                ink_mma(s[n], qa[k], b);
                ink_mma(s[n], qa[k + 1], b + 2);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const long long own = a.pos + tok[i];
            float rr[NR];
            const float* rp = rs + ((16 * sub + gid + 8 * i) * G + hg) * NR;
#pragma unroll
            for (int q = 0; q < NR; ++q) rr[q] = rp[q];
            float mx = neg_inf();
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    const long long key = k0 + 8 * n + 2 * tig + j % 2;
                    float v = neg_inf();
                    if (tok[i] < a.rows && key <= own && (a.window <= 0 || key > own - a.window)) {
                        const long long d = own - key;
                        float add = 0.0f;
                        if (d < a.ext) {
                            const float4* col = reinterpret_cast<const float4*>(a.rel_bias + (size_t) d * NR);
#pragma unroll
                            for (int q = 0; q < NR / 4; ++q) {
                                const float4 c = __ldg(col + q);
                                add += c.x * rr[4 * q];
                                add += c.y * rr[4 * q + 1];
                                add += c.z * rr[4 * q + 2];
                                add += c.w * rr[4 * q + 3];
                            }
                        }
                        const float bias = __half2float(__float2half_rn(add - sink[i]));
                        v = s[n][j] * a.scale + bias;
                    }
                    s[n][j] = v;
                    mx = fmaxf(mx, v);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float now = fmaxf(m[i], mx), base = now == neg_inf() ? 0.0f : now;
            const float f = expf(m[i] - base);
            m[i] = now;
            l[i] *= f;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][2 * i] *= f;
                o[n][2 * i + 1] *= f;
            }
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int j = 2 * i; j < 2 * i + 2; ++j) {
                    s[n][j] = __half2float(__float2half(expf(s[n][j] - base)));
                    l[i] += s[n][j];
                }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t pa[4] = {ink_h2(s[2 * k][0], s[2 * k][1]), ink_h2(s[2 * k][2], s[2 * k][3]),
                                    ink_h2(s[2 * k + 1][0], s[2 * k + 1][1]), ink_h2(s[2 * k + 1][2], s[2 * k + 1][3])};
#pragma unroll
            for (int n = 0; n < 16; n += 2) {
                uint32_t b[4];
                ink_ldsm4(b, &vs[buf][16 * k + lane % 8 + 8 * (lane / 8 % 2)][8 * n + 8 * (lane / 16)], true);
                ink_mma(o[n], pa, b);
                ink_mma(o[n + 1], pa, b + 2);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
        if (tok[i] >= a.rows) continue;
        const float inv = 1.0f / (l[i] + expf(0.0f - m[i]));
        const size_t at = ((size_t) tok[i] * a.n_head + head) * DIM + 2 * tig;
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float v = o[n][2 * i + e] * inv;
                if (a.gate) v *= 1.0f / (1.0f + expf(-a.gate[at + 8 * n + e]));
                a.out[at + 8 * n + e] = v;
            }
    }
#else
    (void) a;
#endif
}

#if !defined(__HIPCC__)
int flash_ptx() {
    static const int ptx = [] {
        cudaFuncAttributes f{};
        return cudaFuncGetAttributes(&f, ink_flash_kernel<kF16, kF16, 3, 64>) == cudaSuccess ? f.ptxVersion : 0;
    }();
    return ptx;
}

bool flash_device_ok() {
    static std::atomic<int> ok_cache[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return false;
    }
    int v = ok_cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        v = (major >= 8 && flash_ptx() >= 80) ? 2 : 1;
        ok_cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

template <int KF, int VF, int G, int TOKENS>
void launch_flash_t(const AttnArgs& a, void* stream) {
    static std::atomic<bool> set[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const size_t smem = flash_smem(G, TOKENS);
    if (dev < 0 || dev >= 16 || !set[dev].load(std::memory_order_relaxed)) {
        const cudaError_t e =
            cudaFuncSetAttribute(ink_flash_kernel<KF, VF, G, TOKENS>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) smem);
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("inkling2 flash smem: ") + cudaGetErrorString(e));
        if (dev >= 0 && dev < 16) set[dev].store(true, std::memory_order_relaxed);
    }
    ink_flash_kernel<KF, VF, G, TOKENS>
        <<<dim3(blocks_for((size_t) a.rows, TOKENS), (unsigned) a.n_kv), TOKENS / 16 * G * 32, smem, cs(stream)>>>(a);
    check("flash attend");
}

template <int KF, int VF>
bool launch_flash_pair(const AttnArgs& a, int per, void* stream) {
    if (per == 3) {
        if (a.rows <= 32) launch_flash_t<KF, VF, 3, 32>(a, stream);
        else launch_flash_t<KF, VF, 3, 64>(a, stream);
        return true;
    }
    if (per == 1) { launch_flash_t<KF, VF, 1, 64>(a, stream); return true; }
    if (per == 2) { launch_flash_t<KF, VF, 2, 64>(a, stream); return true; }
    if (per == 4) { launch_flash_t<KF, VF, 4, 64>(a, stream); return true; }
    return false;
}

bool try_flash(const AttnArgs& a, int kfmt, int vfmt, void* stream) {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_INK_FLASH");
        return v && v[0] == '0';
    }();
    if (off || a.at || a.rows < 32 || a.dim != 128 || a.n_rel != kFlashRel) return false;
    const int per = a.n_head / a.n_kv;
    if (per < 1 || per > 4 || !flash_device_ok()) return false;
    if (kfmt == kF16 && vfmt == kF16) return launch_flash_pair<kF16, kF16>(a, per, stream);
    if (kfmt == kQ8 && vfmt == kQ8) return launch_flash_pair<kQ8, kQ8>(a, per, stream);
    if (kfmt == kQ4 && vfmt == kQ4) return launch_flash_pair<kQ4, kQ4>(a, per, stream);
    if (kfmt == kQ8 && vfmt == kQ4) return launch_flash_pair<kQ8, kQ4>(a, per, stream);
    return false;
}
#endif

__global__ void finish_kernel(float* l, int nv, int nreal, size_t total, float cap) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    if ((int) (j % nv) >= nreal) l[j] = -1e30f;   // the padding rows of the output matrix: never picked
    else if (cap > 0.f) l[j] = cap * tanhf(l[j] / cap);
}

}  // namespace

void norm_rows(const float* x, int x_stride, const float* w, float* y, int y_stride, int n, int rows, float eps,
               void* stream) {
    if (rows <= 0) return;
    norm_rows_kernel<<<rows, 256, 0, cs(stream)>>>(x, x_stride, w, y, y_stride, n, eps);
    check("norm_rows");
}

void mix(const MixStates& s, const float* queries, int nq, float* out, int n, int rows, void* stream) {
    if (rows <= 0) return;
    if (s.n < 1 || s.n > kMixMax || nq < 1 || nq > kQueriesMax) throw std::logic_error("inkling2 mix: bad shape");
    mix_kernel<<<rows, 256, 0, cs(stream)>>>(s, queries, nq, out, n);
    check("mix");
}

void mix_norm(const MixStates& s, const float* query, const float* norm_w, float* norm_out, void* q8, int n, int rows,
              float eps, void* stream) {
    if (rows <= 0) return;
    if (s.n < 1 || s.n > kMixMax) throw std::logic_error("inkling2 mix_norm: bad shape");
    if (q8 && (n % 32) != 0) throw std::logic_error("inkling2 mix_norm: q8 requires n % 32 == 0");
    mix_norm_kernel<<<rows, 256, 0, cs(stream)>>>(s, query, norm_w, norm_out, (Q81Blk*) q8, n, eps);
    check("mix_norm");
}

void control_apply(float* cur, int cur_stride, const float* msg, int msg_stride, const float* gain,
                   const float* forget, int n, int rows, void* stream) {
    const size_t total = (size_t) n * rows;
    if (!total) return;
    control_kernel<<<blocks_for(total, 256), 256, 0, cs(stream)>>>(cur, cur_stride, msg, msg_stride, gain, forget, n,
                                                                   rows);
    check("control");
}

void norm_cat_pair(const float* x, int x_stride, const float* msg, int msg_stride, float* cat, int n, int rows,
                   float eps, void* stream) {
    if (rows <= 0) return;
    norm_cat_pair_kernel<false><<<dim3((unsigned) rows, 2u), 256, 0, cs(stream)>>>(x, x_stride, msg, msg_stride, cat, n, eps);
    check("norm_cat_pair");
}

void norm_cat_pair_bf16(const float* x, int x_stride, const float* msg, int msg_stride, uint16_t* cat_bf16, int n,
                        int rows, float eps, void* stream) {
    if (rows <= 0) return;
    norm_cat_pair_kernel<true><<<dim3((unsigned) rows, 2u), 256, 0, cs(stream)>>>(x, x_stride, msg, msg_stride, cat_bf16, n, eps);
    check("norm_cat_pair_bf16");
}

void control_apply_norm(const float* cur, int cur_stride, const float* msg, int msg_stride, const float* gain,
                        const float* forget, const float* norm_w, float* out, int out_stride, int n, int rows,
                        float eps, void* stream) {
    if (rows <= 0) return;
    control_apply_norm_kernel<<<(unsigned) rows, 256, 0, cs(stream)>>>(cur, cur_stride, msg, msg_stride, gain, forget,
                                                                       norm_w, out, out_stride, n, eps);
    check("control_apply_norm");
}

void ctrl_down_bf16(const CtrlDownSet& d, int n_embd, int rank, int rows, void* stream) {
    if (rows <= 0 || d.count <= 0) return;
    if (d.count > 3) throw std::logic_error("inkling2 ctrl_down_bf16: count > 3");
    const unsigned blocks = (unsigned) (d.count * rank);
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int c = std::min(8, rows - r0);
        switch (c) {
            case 1: ctrl_down_bf16_kernel<1><<<blocks, 256, 0, cs(stream)>>>(d, n_embd, rank, r0); break;
            case 2: ctrl_down_bf16_kernel<2><<<blocks, 256, 0, cs(stream)>>>(d, n_embd, rank, r0); break;
            case 3: ctrl_down_bf16_kernel<3><<<blocks, 256, 0, cs(stream)>>>(d, n_embd, rank, r0); break;
            case 4: ctrl_down_bf16_kernel<4><<<blocks, 256, 0, cs(stream)>>>(d, n_embd, rank, r0); break;
            case 5: ctrl_down_bf16_kernel<5><<<blocks, 256, 0, cs(stream)>>>(d, n_embd, rank, r0); break;
            case 6: ctrl_down_bf16_kernel<6><<<blocks, 256, 0, cs(stream)>>>(d, n_embd, rank, r0); break;
            case 7: ctrl_down_bf16_kernel<7><<<blocks, 256, 0, cs(stream)>>>(d, n_embd, rank, r0); break;
            default: ctrl_down_bf16_kernel<8><<<blocks, 256, 0, cs(stream)>>>(d, n_embd, rank, r0); break;
        }
    }
    check("ctrl_down_bf16");
}

void ctrl_gate_bf16(const CtrlGateSet& g, int n_embd, int rank, int rows, void* stream) {
    if (rows <= 0 || g.count <= 0) return;
    if (g.count > 3) throw std::logic_error("inkling2 ctrl_gate_bf16: count > 3");
    const unsigned blocks = blocks_for((size_t) n_embd, 8);
    for (int r0 = 0; r0 < rows; r0 += 8) {
        const int c = std::min(8, rows - r0);
        switch (c) {
            case 1: ctrl_gate_bf16_kernel<1><<<blocks, 256, 0, cs(stream)>>>(g, n_embd, rank, r0); break;
            case 2: ctrl_gate_bf16_kernel<2><<<blocks, 256, 0, cs(stream)>>>(g, n_embd, rank, r0); break;
            case 3: ctrl_gate_bf16_kernel<3><<<blocks, 256, 0, cs(stream)>>>(g, n_embd, rank, r0); break;
            case 4: ctrl_gate_bf16_kernel<4><<<blocks, 256, 0, cs(stream)>>>(g, n_embd, rank, r0); break;
            case 5: ctrl_gate_bf16_kernel<5><<<blocks, 256, 0, cs(stream)>>>(g, n_embd, rank, r0); break;
            case 6: ctrl_gate_bf16_kernel<6><<<blocks, 256, 0, cs(stream)>>>(g, n_embd, rank, r0); break;
            case 7: ctrl_gate_bf16_kernel<7><<<blocks, 256, 0, cs(stream)>>>(g, n_embd, rank, r0); break;
            default: ctrl_gate_bf16_kernel<8><<<blocks, 256, 0, cs(stream)>>>(g, n_embd, rank, r0); break;
        }
    }
    check("ctrl_gate_bf16");
}

void conv(float* x, int ch, const float* w, const float* dyn, int heads, float* hist, int hist_stride, int nc,
          int rows, void* stream, float* snap, size_t snap_stride, unsigned snaps) {
    if (rows <= 0) return;
    if (nc < 1 || nc > kNcMax || (dyn && (heads < 1 || ch % heads)))
        throw std::logic_error("inkling2 conv: bad shape");
    const float sc = 1.f / sqrtf((float) ((dyn ? 2 : 1) * nc + 1));
    conv_kernel<<<blocks_for((size_t) ch, 128), 128, 0, cs(stream)>>>(x, ch, w, dyn, dyn ? ch / heads : ch, heads,
                                                                      hist, hist_stride, nc, rows, sc,
                                                                      snap, snap_stride, snaps);
    check("conv");
}

void conv_add(const float* x, int ch, const float* w, float* hist, int hist_stride, int nc, float* cur, int cur_stride,
              float* save, int save_stride, int mode, void* stream) {
    (void) cur_stride, (void) save_stride;
    if (nc < 1 || nc > kNcMax) throw std::logic_error("inkling2 conv_add: bad nc");
    const float sc = 1.f / sqrtf((float) (nc + 1));
    conv_add_kernel<<<blocks_for((size_t) ch, 256), 256, 0, cs(stream)>>>(x, ch, w, hist, hist_stride, nc, sc, cur,
                                                                          save, mode);
    check("conv_add");
}

void conv_add_rows(const float* x, int ch, const float* w, float* hist, int hist_stride, int nc, float* cur,
                   int cur_stride, float* save, int save_stride, int mode, int rows, void* stream, float* snap,
                   size_t snap_stride, unsigned snaps) {
    if (rows <= 0) return;
    if (rows == 1 && !(snap && snaps)) {
        conv_add(x, ch, w, hist, hist_stride, nc, cur, cur_stride, save, save_stride, mode, stream);
        return;
    }
    if (nc < 1 || nc > kNcMax) throw std::logic_error("inkling2 conv_add_rows: bad nc");
    const float sc = 1.f / sqrtf((float) (nc + 1));
    const dim3 grid(blocks_for((size_t) ch, 128), blocks_for((size_t) rows, kConvTile));
    conv_add_batch_kernel<<<grid, 128, 0, cs(stream)>>>(x, ch, w, hist, hist_stride, nc, rows, sc, cur, cur_stride,
                                                        save, save_stride, mode);
    if (nc > 1)
        conv_hist_update_kernel<<<blocks_for((size_t) ch, 256), 256, 0, cs(stream)>>>(
            x, ch, hist, hist_stride, nc, rows, snap, snap_stride, snaps);
    check("conv_add_rows");
}

void clip(float* x, int dim, int heads, int rows, const float* scale, float thr, void* stream) {
    if (rows <= 0) return;
    clip_kernel<<<(unsigned) rows * heads, 32, 0, cs(stream)>>>(x, dim, heads, scale, thr);
    check("clip");
}

void tau_scale(float* x, int width, int rows, int64_t pos0, float floor, float alpha, void* stream,
               const long long* at) {
    const size_t total = (size_t) width * rows;
    if (!total) return;
    tau_kernel<<<blocks_for(total, 256), 256, 0, cs(stream)>>>(x, width, rows, (long long) pos0, floor, alpha, at);
    check("tau");
}

void sigmoid_gate(float* x, const float* g, int64_t n, void* stream) {
    if (n <= 0) return;
    gate_kernel<<<blocks_for((size_t) n, 256), 256, 0, cs(stream)>>>(x, g, (size_t) n);
    check("gate");
}

void add_rows(float* x, int x_stride, const float* a, int n, int rows, void* stream) {
    const size_t total = (size_t) n * rows;
    if (!total) return;
    add_rows_kernel<<<blocks_for(total, 256), 256, 0, cs(stream)>>>(x, x_stride, a, n, rows);
    check("add_rows");
}

void copy_rows(const float* x, int x_stride, float* y, int y_stride, int n, int rows, void* stream) {
    const size_t total = (size_t) n * rows;
    if (!total) return;
    copy_rows_kernel<<<blocks_for(total, 256), 256, 0, cs(stream)>>>(x, x_stride, y, y_stride, n, rows);
    check("copy_rows");
}

void qkv_post(const QkvPost& p, void* stream) {
    const int kvd = p.kv_heads * p.dim;
    const int rows = p.rows > 0 ? p.rows : 1;
    auto run_apart = [&] {
        conv(p.k, kvd, p.k_conv, p.dk, p.kv_heads, p.k_hist, p.hist_stride, p.nc, rows, stream,
             p.k_snap, p.snap_stride, p.snaps);
        conv(p.v, kvd, p.v_conv, p.dv, p.kv_heads, p.v_hist, p.hist_stride, p.nc, rows, stream,
             p.v_snap, p.snap_stride, p.snaps);
        clip(p.q, p.dim, p.heads, rows, p.q_clip, p.qk_thr, stream);
        clip(p.k, p.dim, p.kv_heads, rows, nullptr, p.qk_thr, stream);
        norm_rows(p.v, p.dim, nullptr, p.v, p.dim, p.dim, rows * p.kv_heads, p.rms_eps, stream);
        clip(p.rr, p.n_rel, p.heads, rows, p.rel_clip, p.rel_thr, stream);
        if (p.full) {
            tau_scale(p.q, p.heads * p.dim, rows, p.pos0, p.log_floor, p.log_alpha, stream, p.at);
            tau_scale(p.rr, p.heads * p.n_rel, rows, p.pos0, p.log_floor, p.log_alpha, stream, p.at);
        }
        auto st = [&](const float* x, void* code, uint16_t* scale, int fmt) {
            auto put = [&](const float* xp, int64_t dst_pos, int cnt) {
                if (fmt == kQ8) {
                    if (p.at) strata::poly::store_q8_at(xp, (int8_t*) code, scale, kvd, p.at, cnt, p.ring, stream);
                    else strata::poly::store_q8(xp, (int8_t*) code, scale, kvd, dst_pos, cnt, stream);
                } else if (fmt == kQ4) {
                    if (p.at) strata::poly::store_q4_at(xp, (uint8_t*) code, scale, kvd, p.at, cnt, p.ring, stream);
                    else strata::poly::store_q4(xp, (uint8_t*) code, scale, kvd, dst_pos, cnt, stream);
                } else {
                    if (p.at) strata::poly::store_f16_at(xp, (uint16_t*) code, kvd, p.at, cnt, p.ring, stream);
                    else strata::poly::store_f16(xp, (uint16_t*) code, kvd, dst_pos, cnt, stream);
                }
            };
            if (p.ring > 0 && !p.at) {
                const int r0 = (int) (p.pos0 % p.ring), head = std::min(rows, p.ring - r0);
                put(x, r0, head);
                if (head < rows) put(x + (size_t) head * kvd, 0, rows - head);
            } else {
                put(x, p.pos0, rows);
            }
        };
        st(p.k, p.k_code, p.k_scale, p.kfmt);
        st(p.v, p.v_code, p.v_scale, p.vfmt);
    };
    if (p.dim > 128 || p.n_rel > 128 || p.nc < 1 || p.nc > kNcMax || rows > 65535) {
        run_apart();
        return;
    }
#if defined(__HIPCC__)
    // HIP runs separate launches to avoid ROCm hang on qkv_post_kernel.
    run_apart();
    return;
#else
    const float ksc = 1.f / sqrtf((float) ((p.dk ? 2 : 1) * p.nc + 1));
    const float vsc = 1.f / sqrtf((float) ((p.dv ? 2 : 1) * p.nc + 1));
    const int key = p.kfmt * 3 + p.vfmt;
    const bool has_snap = p.snaps != 0 && (p.k_snap != nullptr || p.v_snap != nullptr);
    if (rows == 1 && !has_snap) {
        const unsigned grid = (unsigned) (2 * p.heads + 2 * p.kv_heads);
        switch (key) {
            case kF16 * 3 + kF16: qkv_post_kernel<kF16, kF16><<<grid, 128, 0, cs(stream)>>>(p, ksc, vsc); break;
            case kQ8 * 3 + kQ8: qkv_post_kernel<kQ8, kQ8><<<grid, 128, 0, cs(stream)>>>(p, ksc, vsc); break;
            case kQ4 * 3 + kQ4: qkv_post_kernel<kQ4, kQ4><<<grid, 128, 0, cs(stream)>>>(p, ksc, vsc); break;
            case kQ8 * 3 + kQ4: qkv_post_kernel<kQ8, kQ4><<<grid, 128, 0, cs(stream)>>>(p, ksc, vsc); break;
            default: run_apart(); return;
        }
    } else {
        const dim3 grid((unsigned) (2 * p.heads + 2 * p.kv_heads), (unsigned) rows);
        switch (key) {
            case kF16 * 3 + kF16: qkv_post_batch_kernel<kF16, kF16><<<grid, 128, 0, cs(stream)>>>(p, ksc, vsc); break;
            case kQ8 * 3 + kQ8: qkv_post_batch_kernel<kQ8, kQ8><<<grid, 128, 0, cs(stream)>>>(p, ksc, vsc); break;
            case kQ4 * 3 + kQ4: qkv_post_batch_kernel<kQ4, kQ4><<<grid, 128, 0, cs(stream)>>>(p, ksc, vsc); break;
            case kQ8 * 3 + kQ4: qkv_post_batch_kernel<kQ8, kQ4><<<grid, 128, 0, cs(stream)>>>(p, ksc, vsc); break;
            default: run_apart(); return;
        }
        if (p.nc > 1)
            qkv_hist_update_kernel<<<blocks_for((size_t) kvd, 256), 256, 0, cs(stream)>>>(
                p.k, p.v, kvd, p.k_hist, p.v_hist, p.hist_stride, p.nc, rows, p.k_snap, p.v_snap, p.snap_stride,
                p.snaps);
    }
    check("qkv_post");
#endif
}

size_t attend_floats(int heads, int kv_heads, int dim, int64_t keys) {
    const int64_t block = (int64_t) value_warps(heads, kv_heads, dim) * kValueKeys;
    return (size_t) heads * ((size_t) keys + 1 + (size_t) ((keys + block - 1) / block) * (size_t) dim);
}

void attend(const float* q, const float* r, const float* sink, const float* rel_bias, int ext, KvSide kc,
            KvSide vc, int64_t pos0, int rows, int window, float* out, int heads, int kv_heads, int dim,
            int n_rel, float scale, float* score, size_t score_floats, void* stream, const long long* at,
            int sized, int ring, const float* gate) {
    if (rows <= 0) return;
    if (dim > 1024 || dim % 32 || heads % kv_heads) throw std::logic_error("inkling2 attend: bad shape");
    for (const KvSide* s : {&kc, &vc})
        if (s->fmt < kF16 || s->fmt > kQ4 || (s->fmt != kF16 && !s->scale))
            throw std::logic_error("inkling2 attend: bad cache format");
    if (at && sized < 1) throw std::logic_error("inkling2 attend: a recorded launch needs its size");

    static const bool force_ref = [] {
        const char* v = std::getenv("STRATA_INK_REF_ATTN");
        return v && v[0] == '1';
    }();

    AttnArgs a{q, r, sink, rel_bias, kc.code, kc.scale, vc.code, vc.scale, gate, score, out,
               (long long) pos0, at, rows, window, ring, ext, heads, kv_heads, dim, n_rel, scale};

#if !defined(__HIPCC__)
    if (!force_ref && try_flash(a, kc.fmt, vc.fmt, stream)) return;
#endif

    // Parallel Split-K path (decode, sm_75 TU117, HIP gfx1033, and non-flash shapes of dim 64/128)
    const int per = heads / kv_heads;
    const bool split_ok = !force_ref && (dim == 64 || dim == 128) && per >= 1 && per <= kMaxPer && n_rel <= 32;
    if (split_ok) {
        const int64_t last = at ? (int64_t) sized : pos0 + rows;
        const int nk_max = (int) (window > 0 ? std::min<int64_t>(window, last) : last);
        const int warps = value_warps(heads, kv_heads, dim);
        const int n_parts = (nk_max + warps * kValueKeys - 1) / (warps * kValueKeys);
        const size_t need_one = attend_floats(heads, kv_heads, dim, nk_max);
        if (score_floats >= need_one && nk_max > 0) {
            const int chunk = (int) std::min<size_t>(score_floats / need_one, (size_t) rows);
            float* norm = score + (size_t) chunk * heads * nk_max;
            float* parts = norm + (size_t) chunk * heads;
            const size_t value_shared = (size_t) warps * per * dim * sizeof(float);
            const auto run_score = [&](int m, int t0) {
                const int steps = score_steps(m * kv_heads, nk_max), keys = kScoreWarps * kScoreKeys * steps;
                const dim3 sg((unsigned) (m * kv_heads), blocks_for((size_t) nk_max, keys));
#define INK_SK(KF, LH) ink_score_kernel<KF, LH><<<sg, kScoreWarps * 32, 0, cs(stream)>>>(a, t0, nk_max, steps)
                if (dim == 128) {
                    if (kc.fmt == kQ8) INK_SK(kQ8, 4);
                    else if (kc.fmt == kQ4) INK_SK(kQ4, 4);
                    else INK_SK(kF16, 4);
                } else {
                    if (kc.fmt == kQ8) INK_SK(kQ8, 2);
                    else if (kc.fmt == kQ4) INK_SK(kQ4, 2);
                    else INK_SK(kF16, 2);
                }
#undef INK_SK
            };
            const auto run_value = [&](int m, int t0) {
                const dim3 vg((unsigned) (m * kv_heads), (unsigned) n_parts);
                if (n_parts == 1) {
#define INK_VK1(VF) ink_value_kernel<VF, true><<<vg, warps * 32, value_shared, cs(stream)>>>(a, t0, nk_max, parts, 1, norm)
                    if (vc.fmt == kQ8) INK_VK1(kQ8);
                    else if (vc.fmt == kQ4) INK_VK1(kQ4);
                    else INK_VK1(kF16);
#undef INK_VK1
                } else {
#define INK_VK(VF) ink_value_kernel<VF, false><<<vg, warps * 32, value_shared, cs(stream)>>>(a, t0, nk_max, parts, n_parts, norm)
                    if (vc.fmt == kQ8) INK_VK(kQ8);
                    else if (vc.fmt == kQ4) INK_VK(kQ4);
                    else INK_VK(kF16);
#undef INK_VK
                }
            };
            for (int t0 = 0; t0 < rows; t0 += chunk) {
                const int m = std::min(chunk, rows - t0);
                run_score(m, t0);
                check("ink_score");
                ink_softmax_kernel<<<(unsigned) (m * heads), kAttnSoftThreads, 0, cs(stream)>>>(a, t0, nk_max, norm);
                check("ink_softmax");
                run_value(m, t0);
                check("ink_value");
                if (n_parts > 1) {
                    ink_join_kernel<<<(unsigned) (m * heads), 128, 0, cs(stream)>>>(a, t0, parts, n_parts, norm);
                    check("ink_join");
                }
            }
            return;
        }
    }

    // Reference fallback (STRATA_INK_REF_ATTN=1 or unusually large heads)
    const auto scores = [&](dim3 g, int64_t kbase, int nkeys, int t0) {
#define INK_SCORE(F)                                                                                                    \
    score_kernel<F><<<g, 256, 0, cs(stream)>>>(q, r, sink, rel_bias, ext, kc.code, kc.scale, (long long) pos0, t0,      \
                                               (long long) kbase, nkeys, window, ring, score, heads, kv_heads, dim,     \
                                               n_rel, scale, at)
        if (kc.fmt == kQ8) INK_SCORE(kQ8);
        else if (kc.fmt == kQ4) INK_SCORE(kQ4);
        else INK_SCORE(kF16);
#undef INK_SCORE
    };
    const auto values = [&](int64_t kbase, int nkeys, int t0, int c) {
        const dim3 g((unsigned) heads, (unsigned) c);
        const unsigned threads = (unsigned) std::max(dim, 32);
#define INK_VALUES(F)                                                                                                   \
    pv_kernel<F><<<g, threads, 0, cs(stream)>>>(score, nkeys, (long long) kbase, vc.code, vc.scale, heads, kv_heads,    \
                                                dim, out, t0, (long long) pos0, window, ring, at, gate)
        if (vc.fmt == kQ8) INK_VALUES(kQ8);
        else if (vc.fmt == kQ4) INK_VALUES(kQ4);
        else INK_VALUES(kF16);
#undef INK_VALUES
    };
    for (int t0 = 0; t0 < rows;) {
        int c = rows - t0;
        int64_t kbase = 0, nkeys = sized;
        if (at) {
            while (c > 1 && (size_t) c * heads * (size_t) sized > score_floats) c = (c + 1) / 2;
        } else {
            const int64_t first = pos0 + t0;
            kbase = window > 0 ? std::max<int64_t>(0, first - window + 1) : 0;
            while (c > 1 && (size_t) c * heads * (size_t) (first + c - kbase) > score_floats) c = (c + 1) / 2;
            nkeys = first + c - kbase;
        }
        if ((size_t) heads * (size_t) nkeys > score_floats || nkeys > INT32_MAX)
            throw std::logic_error("inkling2 attend: the scores have no room for one token");
        const dim3 sg(blocks_for((size_t) nkeys, 8), (unsigned) heads, (unsigned) c);
        scores(sg, kbase, (int) nkeys, t0);
        check("attend scores");
        values(kbase, (int) nkeys, t0, c);
        check("attend values");
        t0 += c;
    }
}

namespace {
__global__ void situ_kernel(const float* __restrict__ gu, float* __restrict__ h, Q81Blk* __restrict__ q8, int n_ff,
                            SituGroups g, float beta, float linear_beta) {
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ff) return;
    float s = 1.f;
    if (g.n == 1) {
        s = g.scale[0];
    } else if (g.n > 1) {
        int lo = 0, hi = g.n - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (r >= g.start[mid + 1]) lo = mid + 1;
            else hi = mid;
        }
        s = g.scale[lo];
    }
    float a = gu[(size_t) r * 2 * n_ff + i], b = gu[(size_t) r * 2 * n_ff + n_ff + i];
    if (s != 1.f) {
        a *= s;
        b *= s;
    }
    const float act = beta * tanhf(a / beta) / (1.f + expf(-a));
    const float lin = linear_beta > 0.f ? linear_beta * tanhf(b / linear_beta) : b;
    const float val = act * lin;
    const size_t idx = (size_t) r * n_ff + i;
    if (h) h[idx] = val;
    if (q8) q8_put_ink(q8, idx, val);
}
}  // namespace

void situ_rows(const float* gu, float* h, int n_ff, int rows, const SituGroups& g, float beta, float linear_beta,
               void* stream, void* q8) {
    if (rows <= 0) return;
    if (g.n < 1 || g.n > kSituGroups || g.start[0] != 0 || g.start[g.n] != rows)
        throw std::logic_error("inkling2 situ_rows: the groups do not cover the rows");
    if (q8 && (n_ff % 32) != 0) throw std::logic_error("inkling2 situ_rows: q8 requires n_ff % 32 == 0");
    situ_kernel<<<dim3(blocks_for((size_t) n_ff, 256), (unsigned) rows), 256, 0, cs(stream)>>>(
        gu, h, (Q81Blk*) q8, n_ff, g, beta, linear_beta);
    check("situ_rows");
}

namespace {
__global__ void situ_ids_kernel(const float* __restrict__ gu, float* __restrict__ h, Q81Blk* __restrict__ q8, int n_ff,
                                const int32_t* __restrict__ ids, const float* __restrict__ scale, float beta,
                                float linear_beta) {
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ff) return;
    const float s = scale ? scale[ids[r]] : 1.f;
    float a = gu[(size_t) r * 2 * n_ff + i], b = gu[(size_t) r * 2 * n_ff + n_ff + i];
    if (s != 1.f) {
        a *= s;
        b *= s;
    }
    const float act = beta * tanhf(a / beta) / (1.f + expf(-a));
    const float lin = linear_beta > 0.f ? linear_beta * tanhf(b / linear_beta) : b;
    const float val = act * lin;
    const size_t idx = (size_t) r * n_ff + i;
    if (h) h[idx] = val;
    if (q8) q8_put_ink(q8, idx, val);
}
}  // namespace

void situ_rows_ids(const float* gu, float* h, int n_ff, int rows, const int32_t* ids, const float* scale, float beta,
                   float linear_beta, void* stream, void* q8) {
    if (rows <= 0) return;
    if (rows > 65535) throw std::logic_error("inkling2 situ_rows_ids: more than 65535 rows");
    if (q8 && (n_ff % 32) != 0) throw std::logic_error("inkling2 situ_rows_ids: q8 requires n_ff % 32 == 0");
    situ_ids_kernel<<<dim3(blocks_for((size_t) n_ff, 256), (unsigned) rows), 256, 0, cs(stream)>>>(
        gu, h, (Q81Blk*) q8, n_ff, ids, scale, beta, linear_beta);
    check("situ_rows_ids");
}

void finish_logits(float* logits, int n_vocab, int n_real, int rows, float cap, void* stream) {
    const size_t total = (size_t) n_vocab * rows;
    if (!total) return;
    finish_kernel<<<blocks_for(total, 256), 256, 0, cs(stream)>>>(logits, n_vocab, n_real, total, cap);
    check("finish_logits");
}

// ---- DFlash / DSpark drafter (hardware FP16/BF16, ring + graph `at`, Split-K attend, device-side prev_dev) ----
namespace {

constexpr int kDsSplits = 32;

__global__ void dflash_store_kernel(const float* __restrict__ src, int src_stride, uint16_t* __restrict__ dst,
                                    long long pos0, int slot, int n_embd, int ring, const long long* __restrict__ at) {
    const int d = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= n_embd) return;
    const int t = (int) blockIdx.y;
    long long p = at ? at[2 * t] : pos0 + t;
    if (ring > 0) p %= ring;
    const size_t off = ((size_t) p * 4u + (size_t) slot) * (size_t) n_embd + (size_t) d;
    dst[off] = __half_as_ushort(__float2half(src[(size_t) t * (size_t) src_stride + (size_t) d]));
}

__global__ void dflash_mix_kernel(const uint16_t* __restrict__ h4, const float* __restrict__ w4, float* __restrict__ out,
                                  int n_embd, long long pos0, int ring, const long long* __restrict__ at,
                                  int at_offset) {
    const int d = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= n_embd) return;
    const int t = (int) blockIdx.y;
    long long p = (at ? at[0] + at_offset : pos0) + t;
    if (ring > 0) p %= ring;
    const uint16_t* base = h4 + (size_t) p * 4u * (size_t) n_embd + (size_t) d;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) s += w4[k] * __half2float(__ushort_as_half(base[(size_t) k * (size_t) n_embd]));
    out[(size_t) t * (size_t) n_embd + (size_t) d] = s;
}

__global__ void dflash_attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_ctx,
                                     const uint16_t* __restrict__ v_ctx, const float* __restrict__ k_self,
                                     const float* __restrict__ v_self, float* __restrict__ out, long long n_past,
                                     int n_block, int swa_window, int n_head, int n_kv, int head_dim, float scale,
                                     int ring, const long long* __restrict__ at) {
    const int lane = (int) threadIdx.x;
    const int bh = (int) blockIdx.x;
    const int b = bh / n_head;
    const int h = bh - b * n_head;
    const int kvh = h / (n_head / n_kv);
    const int kv_stride = n_kv * head_dim;
    const long long np = at ? at[0] : n_past;
    const float* qp = q + (size_t) bh * (size_t) head_dim;
    float qv[8], acc[8];
    const int iters = (head_dim + 31) >> 5;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        qv[i] = d < head_dim ? qp[d] * scale : 0.f;
        acc[i] = 0.f;
    }
    float m_val = -1e30f, l_val = 0.f;
    const long long p0 = swa_window > 0 && np + b + 1 > (long long) swa_window ? np + b + 1 - swa_window : 0;
    for (long long p = p0; p < np; ++p) {
        const long long crow = ring > 0 ? p % ring : p;
        const size_t off = (size_t) crow * (size_t) kv_stride + (size_t) kvh * (size_t) head_dim;
        float dot = 0.f;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dot += qv[i] * __half2float(__ushort_as_half(k_ctx[off + d]));
        }
        dot = warp_sum(dot);
        const float m_new = fmaxf(m_val, dot), alpha = expf(m_val - m_new), beta = expf(dot - m_new);
        l_val = l_val * alpha + beta;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) acc[i] = acc[i] * alpha + beta * __half2float(__ushort_as_half(v_ctx[off + d]));
        }
        m_val = m_new;
    }
    for (int s = 0; s < n_block; ++s) {
        const size_t off = (size_t) s * (size_t) kv_stride + (size_t) kvh * (size_t) head_dim;
        float dot = 0.f;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dot += qv[i] * k_self[off + d];
        }
        dot = warp_sum(dot);
        const float m_new = fmaxf(m_val, dot), alpha = expf(m_val - m_new), beta = expf(dot - m_new);
        l_val = l_val * alpha + beta;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) acc[i] = acc[i] * alpha + beta * v_self[off + d];
        }
        m_val = m_new;
    }
    const float inv_l = l_val > 0.f ? 1.f / l_val : 0.f;
    float* op = out + (size_t) bh * (size_t) head_dim;
    for (int i = 0; i < iters; ++i) {
        const int d = i * 32 + lane;
        if (d < head_dim) op[d] = acc[i] * inv_l;
    }
}

// Shared-KV Parallel Split-K DFlash attention: each block handles one (kvh, sp) and up to 16 (b, h_in_grp)
// warps, staging kDflashTile keys/values cooperatively in shared memory (cuts HBM KV reads by up to 16x).
constexpr int kDflashTile = 8;
constexpr int kDflashMaxWarps = 16;

__global__ void dflash_part_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_ctx,
                                   const uint16_t* __restrict__ v_ctx, const float* __restrict__ k_self,
                                   const float* __restrict__ v_self, float* __restrict__ part, long long n_past,
                                   int n_block, int swa_window, int n_head, int n_kv, int head_dim, float scale,
                                   int ring, const long long* __restrict__ at, int n_splits, int tiles_q) {
    extern __shared__ __align__(16) uint16_t df_smem[];
    const int stride_sm = head_dim;
    uint16_t* sk = df_smem;                                          // [kDflashTile][head_dim] fp16
    uint16_t* sv = df_smem + (size_t) kDflashTile * stride_sm;       // [kDflashTile][head_dim] fp16

    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int n_warps = (int) blockDim.x >> 5;
    const int kvh = (int) blockIdx.x / tiles_q;
    const int qt = (int) blockIdx.x - kvh * tiles_q;
    const int sp = (int) blockIdx.y;
    const int per = n_head / n_kv;
    const int total_q = n_block * per;
    const int q_idx = qt * kDflashMaxWarps + warp;
    const bool active = q_idx < total_q;
    const int b = active ? (q_idx / per) : 0;
    const int h = active ? (kvh * per + (q_idx - b * per)) : 0;
    const int bh = b * n_head + h;
    const int kv_stride = n_kv * head_dim;

    const long long np = at ? at[0] : n_past;
    const long long p0_min = swa_window > 0 && np + 1 > (long long) swa_window ? np + 1 - swa_window : 0;
    const long long p0_b = swa_window > 0 && np + b + 1 > (long long) swa_window ? np + b + 1 - swa_window : 0;
    const long long nk_ctx = np > p0_min ? np - p0_min : 0;
    const long long nk_tot = nk_ctx + n_block;
    const long long per_sp = (nk_tot + n_splits - 1) / n_splits;
    const long long k0 = (long long) sp * per_sp;
    const long long k1 = min(nk_tot, k0 + per_sp);
    const size_t part_stride = (size_t) (head_dim + 2);
    const int iters = (head_dim + 31) >> 5;

    if (k0 >= k1) {
        if (active) {
            float* dst = part + ((size_t) bh * n_splits + sp) * part_stride;
            for (int i = 0; i < iters; ++i) {
                const int d = i * 32 + lane;
                if (d < head_dim) dst[d] = 0.f;
            }
            if (lane == 0) {
                dst[head_dim] = neg_inf();
                dst[head_dim + 1] = 0.f;
            }
        }
        return;
    }

    float qv[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        qv[i] = (active && d < head_dim) ? q[(size_t) bh * (size_t) head_dim + d] * scale : 0.f;
        acc[i] = 0.f;
    }
    float m_val = neg_inf(), l_val = 0.f;

    const int tid = (int) threadIdx.x;
    const int n_thr = n_warps * 32;
    const long long ctx_end = min(k1, nk_ctx);
    for (long long kb = k0; kb < ctx_end; kb += kDflashTile) {
        const int tile_n = (int) min((long long) kDflashTile, ctx_end - kb);
        const int total_elems = tile_n * head_dim;
        for (int idx = tid; idx < total_elems; idx += n_thr) {
            const int r = idx / head_dim;
            const int d = idx - r * head_dim;
            const long long p = p0_min + kb + r;
            const long long crow = ring > 0 ? p % ring : p;
            const size_t off = (size_t) crow * (size_t) kv_stride + (size_t) kvh * (size_t) head_dim + d;
            sk[idx] = k_ctx[off];
            sv[idx] = v_ctx[off];
        }
        __syncthreads();
        if (active) {
            for (int r = 0; r < tile_n; ++r) {
                const long long p = p0_min + kb + r;
                if (p < p0_b) continue;
                const uint16_t* kr = sk + (size_t) r * stride_sm;
                const uint16_t* vr = sv + (size_t) r * stride_sm;
                float dot = 0.f;
                for (int i = 0; i < iters; ++i) {
                    const int d = i * 32 + lane;
                    if (d < head_dim) dot += qv[i] * __half2float(__ushort_as_half(kr[d]));
                }
                dot = warp_sum(dot);
                const float m_new = fmaxf(m_val, dot);
                const float alpha = m_val == neg_inf() ? 0.f : expf(m_val - m_new);
                const float beta = expf(dot - m_new);
                l_val = l_val * alpha + beta;
                for (int i = 0; i < iters; ++i) {
                    const int d = i * 32 + lane;
                    if (d < head_dim) acc[i] = acc[i] * alpha + beta * __half2float(__ushort_as_half(vr[d]));
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }
    if (active && k1 > nk_ctx) {
        const long long s_start = max(k0, nk_ctx);
        for (long long idx = s_start; idx < k1; ++idx) {
            const int s = (int) (idx - nk_ctx);
            const size_t off = (size_t) s * (size_t) kv_stride + (size_t) kvh * (size_t) head_dim;
            float dot = 0.f;
            for (int i = 0; i < iters; ++i) {
                const int d = i * 32 + lane;
                if (d < head_dim) dot += qv[i] * k_self[off + d];
            }
            dot = warp_sum(dot);
            const float m_new = fmaxf(m_val, dot);
            const float alpha = m_val == neg_inf() ? 0.f : expf(m_val - m_new);
            const float beta = expf(dot - m_new);
            l_val = l_val * alpha + beta;
            for (int i = 0; i < iters; ++i) {
                const int d = i * 32 + lane;
                if (d < head_dim) acc[i] = acc[i] * alpha + beta * v_self[off + d];
            }
            m_val = m_new;
        }
    }
    if (active) {
        float* dst = part + ((size_t) bh * n_splits + sp) * part_stride;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dst[d] = acc[i];
        }
        if (lane == 0) {
            dst[head_dim] = m_val;
            dst[head_dim + 1] = l_val;
        }
    }
}

__global__ void dflash_join_kernel(const float* __restrict__ part, float* __restrict__ out, int head_dim,
                                   int n_splits) {
    const int bh = (int) blockIdx.x, d = (int) threadIdx.x;
    if (d >= head_dim) return;
    const size_t part_stride = (size_t) (head_dim + 2);
    const float* base = part + (size_t) bh * n_splits * part_stride;
    float m = neg_inf();
    for (int sp = 0; sp < n_splits; ++sp) m = fmaxf(m, base[(size_t) sp * part_stride + head_dim]);
    float l = 0.f, acc = 0.f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float ms = base[(size_t) sp * part_stride + head_dim];
        const float ls = base[(size_t) sp * part_stride + head_dim + 1];
        if (ls > 0.f) {
            const float w = expf(ms - m);
            l += w * ls;
            acc += w * base[(size_t) sp * part_stride + d];
        }
    }
    out[(size_t) bh * head_dim + d] = l > 0.f ? acc / l : 0.f;
}

__global__ void dspark_pack_kernel(const float* __restrict__ state, const uint16_t* __restrict__ w1, int prev,
                                   const int32_t* __restrict__ prev_dev, int n_real, const float* __restrict__ h_out,
                                   const float* __restrict__ ctx, float* __restrict__ z, int rank, int n_embd) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= 2 * rank + 2 * n_embd) return;
    if (i < rank) z[i] = state[i];
    else if (i < 2 * rank) {
        const int p = prev_dev ? min(max((int) *prev_dev, 0), n_real - 1) : prev;
        z[i] = bf16_val(w1[(size_t) p * (size_t) rank + (size_t) (i - rank)]);
    } else if (i < 2 * rank + n_embd) z[i] = h_out[i - 2 * rank];
    else z[i] = ctx[i - 2 * rank - n_embd];
}

__global__ void dspark_rnn_kernel(float* __restrict__ state, const float* __restrict__ proj, const float* __restrict__ bias,
                                  float* __restrict__ out_vec, int rank) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rank) return;
    const float g = 1.f / (1.f + expf(-(proj[i] + (bias ? bias[i] : 0.f))));
    const float c = tanhf(proj[rank + i] + (bias ? bias[rank + i] : 0.f));
    state[i] = g * state[i] + (1.f - g) * c;
    out_vec[i] = tanhf(proj[2 * rank + i] + (bias ? bias[2 * rank + i] : 0.f));
}

__global__ void dspark_bias_likeliest_kernel(const float* __restrict__ logits, const float* __restrict__ delta,
                                             const float* __restrict__ bias, int n_real, float cap,
                                             Likeliest* __restrict__ out) {
    __shared__ float part[32];
    __shared__ int first[32];
    const int tid = (int) threadIdx.x;
    auto eval = [&](int i) -> float {
        float v = logits[i] + (delta[i] + (bias ? bias[i] : 0.f));
        if (cap > 0.f) v = cap * tanhf(v / cap);
        return v;
    };
    float m = neg_inf();
    for (int i = tid; i < n_real; i += (int) blockDim.x) m = fmaxf(m, eval(i));
    m = block_max(m, part);
    int at = n_real;
    float sum = 0.0f;
    for (int i = tid; i < n_real; i += (int) blockDim.x) {
        const float v = eval(i);
        if (v == m) at = min(at, i);
        if (v > m - 20.0f) sum += expf(v - m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) at = min(at, __shfl_xor_sync(0xffffffffu, at, o, 32));
    if ((tid & 31) == 0) first[tid >> 5] = at;
    sum = block_sum(sum, part);
    if (tid != 0) return;
    for (int k = 1; k < (int) blockDim.x / 32; ++k) at = min(at, first[k]);
    out->token = at < n_real ? at : 0;
    out->prob = 1.0f / sum;
}

}  // namespace

void dflash_store_h4(const float* src, int src_stride, uint16_t* dst, int64_t pos0, int slot, int n_embd, int rows,
                     void* stream, int ring, const long long* at) {
    if (rows <= 0 || n_embd <= 0) return;
    if (slot < 0 || slot > 3 || rows > 65535) throw std::logic_error("inkling2 dflash_store_h4: bad slot or rows");
    dflash_store_kernel<<<dim3(blocks_for((size_t) n_embd, 256), (unsigned) rows), 256, 0, cs(stream)>>>(
        src, src_stride, dst, (long long) pos0, slot, n_embd, ring, at);
    check("dflash_store_h4");
}

void dflash_mix_h4(const uint16_t* h4, const float* w4, float* out, int n_embd, int rows, void* stream,
                   int64_t pos0, int ring, const long long* at, int at_offset) {
    if (rows <= 0 || n_embd <= 0) return;
    if (rows > 65535) throw std::logic_error("inkling2 dflash_mix_h4: more than 65535 rows");
    dflash_mix_kernel<<<dim3(blocks_for((size_t) n_embd, 256), (unsigned) rows), 256, 0, cs(stream)>>>(
        h4, w4, out, n_embd, (long long) pos0, ring, at, at_offset);
    check("dflash_mix_h4");
}

size_t dflash_attend_floats(int n_head, int n_kv, int n_block, int head_dim) {
    (void) n_kv;
    return (size_t) n_block * (size_t) n_head * (size_t) kDsSplits * (size_t) (head_dim + 2);
}

void dflash_attend(const float* q, const uint16_t* k_ctx, const uint16_t* v_ctx, const float* k_self,
                   const float* v_self, float* out, int64_t n_past, int n_block, int swa_window, int n_head, int n_kv,
                   int head_dim, float scale, void* stream, int ring, const long long* at, float* part,
                   size_t part_floats) {
    if (n_block <= 0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0) return;
    if (head_dim > 256 || n_head % n_kv) throw std::logic_error("inkling2 dflash_attend: bad shape");
    const size_t need = dflash_attend_floats(n_head, n_kv, n_block, head_dim);
    if (part && part_floats >= need) {
        const int n_splits = at ? kDsSplits : (int) std::min<int64_t>(kDsSplits, std::max<int64_t>(1, (n_past + n_block + 31) / 32));
        const int total_q = n_block * (n_head / n_kv);
        const int tiles_q = (total_q + kDflashMaxWarps - 1) / kDflashMaxWarps;
        const int warps = std::min(total_q, kDflashMaxWarps);
        const size_t smem = (size_t) 2 * kDflashTile * (size_t) head_dim * sizeof(uint16_t);
        dflash_part_kernel<<<dim3((unsigned) (n_kv * tiles_q), (unsigned) n_splits), (unsigned) (warps * 32), smem,
                             cs(stream)>>>(
            q, k_ctx, v_ctx, k_self, v_self, part, (long long) n_past, n_block, swa_window, n_head, n_kv, head_dim,
            scale, ring, at, n_splits, tiles_q);
        check("dflash_part");
        dflash_join_kernel<<<(unsigned) (n_block * n_head), (unsigned) std::max(32, head_dim), 0, cs(stream)>>>(
            part, out, head_dim, n_splits);
        check("dflash_join");
        return;
    }
    dflash_attend_kernel<<<(unsigned) (n_block * n_head), 32u, 0, cs(stream)>>>(
        q, k_ctx, v_ctx, k_self, v_self, out, (long long) n_past, n_block, swa_window, n_head, n_kv, head_dim, scale,
        ring, at);
    check("dflash_attend");
}

void dspark_pack_z(const float* state, const uint16_t* w1_bf16, int32_t prev, const float* h_out, const float* ctx,
                   float* z, int rank, int n_embd, void* stream, const int32_t* prev_dev, int n_real) {
    const int total = 2 * rank + 2 * n_embd;
    if (total <= 0) return;
    dspark_pack_kernel<<<blocks_for((size_t) total, 256), 256, 0, cs(stream)>>>(state, w1_bf16, prev, prev_dev, n_real,
                                                                                h_out, ctx, z, rank, n_embd);
    check("dspark_pack_z");
}

void dspark_rnn_step(float* state, const float* proj, const float* bias, float* out_vec, int rank, void* stream) {
    if (rank <= 0) return;
    dspark_rnn_kernel<<<blocks_for((size_t) rank, 256), 256, 0, cs(stream)>>>(state, proj, bias, out_vec, rank);
    check("dspark_rnn_step");
}

void dspark_bias_likeliest(const float* logits, const float* delta, const float* bias, int n_real, float cap,
                           Likeliest* out, void* stream) {
    if (n_real <= 0) return;
    dspark_bias_likeliest_kernel<<<1, 1024, 0, cs(stream)>>>(logits, delta, bias, n_real, cap, out);
    check("dspark_bias_likeliest");
}

}  // namespace strata::poly::ink
