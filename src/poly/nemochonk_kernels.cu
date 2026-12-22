// src/poly/nemochonk_kernels.cu - NemoChonk (Mistral 5) CUDA/HIP kernels.
#include "nemochonk_kernels.hpp"

#include <cublas_v2.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly::nc {
namespace {

constexpr int WARP = 32;

cudaStream_t cs(void* s) { return (cudaStream_t) s; }
int grid(int n, int b) { return (n + b - 1) / b; }

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, WARP);
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, WARP));
    return x;
}

__device__ __forceinline__ float block_sum(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    const int nw = (int) blockDim.x / WARP;
    for (int k = 0; k < nw; ++k) s += part[k];
    __syncthreads();
    return s;
}

__device__ __forceinline__ float neg_inf() {
    return __int_as_float(0xff800000);
}

__device__ __forceinline__ long long position(const long long* at, long long pos, int t) {
    return at ? at[2 * t] : pos + (long long) t;
}

// ---- 1. Static 3-stream Hyper-Connections ----

__global__ void hc_read_norm3_kernel(const float* __restrict__ streams, const float* __restrict__ w_read,
                                     const float* __restrict__ norm_w, float* __restrict__ out,
                                     int n_embd, float eps) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float w0 = w_read[0], w1 = w_read[1], w2 = w_read[2];
    const float* s0 = streams + (size_t(t) * 3 + 0) * n_embd;
    const float* s1 = streams + (size_t(t) * 3 + 1) * n_embd;
    const float* s2 = streams + (size_t(t) * 3 + 2) * n_embd;
    float* y = out + size_t(t) * n_embd;

    float ss = 0.0f;
    const int n4 = n_embd >> 2;
    const float4* v0 = (const float4*) s0;
    const float4* v1 = (const float4*) s1;
    const float4* v2 = (const float4*) s2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = v0[i], b = v1[i], c = v2[i];
        const float x0 = w0 * a.x + w1 * b.x + w2 * c.x;
        const float x1 = w0 * a.y + w1 * b.y + w2 * c.y;
        const float x2 = w0 * a.z + w1 * b.z + w2 * c.z;
        const float x3 = w0 * a.w + w1 * b.w + w2 * c.w;
        ss += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    }
    const float inv = rsqrtf(block_sum(ss, part) / float(n_embd) + eps);
    const float4* nw4 = (const float4*) norm_w;
    float4* y4 = (float4*) y;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = v0[i], b = v1[i], c = v2[i], nw = nw4[i];
        float4 r;
        r.x = (w0 * a.x + w1 * b.x + w2 * c.x) * inv * nw.x;
        r.y = (w0 * a.y + w1 * b.y + w2 * c.y) * inv * nw.y;
        r.z = (w0 * a.z + w1 * b.z + w2 * c.z) * inv * nw.z;
        r.w = (w0 * a.w + w1 * b.w + w2 * c.w) * inv * nw.w;
        y4[i] = r;
    }
}

__global__ void hc_read_dual3_kernel(const float* __restrict__ streams,
                                     const float* __restrict__ wa, const float* __restrict__ na, float* __restrict__ oa,
                                     const float* __restrict__ wb, const float* __restrict__ nb, float* __restrict__ ob,
                                     int n_embd, float eps) {
    __shared__ float part_a[32], part_b[32];
    const int t = blockIdx.x;
    const float a0 = wa[0], a1 = wa[1], a2 = wa[2];
    const float b0 = wb[0], b1 = wb[1], b2 = wb[2];
    const float4* v0 = (const float4*) (streams + (size_t(t) * 3 + 0) * n_embd);
    const float4* v1 = (const float4*) (streams + (size_t(t) * 3 + 1) * n_embd);
    const float4* v2 = (const float4*) (streams + (size_t(t) * 3 + 2) * n_embd);
    const int n4 = n_embd >> 2;

    float ssa = 0.0f, ssb = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 p = v0[i], q = v1[i], r = v2[i];
        const float ax0 = a0 * p.x + a1 * q.x + a2 * r.x;
        const float ax1 = a0 * p.y + a1 * q.y + a2 * r.y;
        const float ax2 = a0 * p.z + a1 * q.z + a2 * r.z;
        const float ax3 = a0 * p.w + a1 * q.w + a2 * r.w;
        ssa += ax0 * ax0 + ax1 * ax1 + ax2 * ax2 + ax3 * ax3;

        const float bx0 = b0 * p.x + b1 * q.x + b2 * r.x;
        const float bx1 = b0 * p.y + b1 * q.y + b2 * r.y;
        const float bx2 = b0 * p.z + b1 * q.z + b2 * r.z;
        const float bx3 = b0 * p.w + b1 * q.w + b2 * r.w;
        ssb += bx0 * bx0 + bx1 * bx1 + bx2 * bx2 + bx3 * bx3;
    }
    const float inv_a = rsqrtf(block_sum(ssa, part_a) / float(n_embd) + eps);
    const float inv_b = rsqrtf(block_sum(ssb, part_b) / float(n_embd) + eps);
    const float4* na4 = (const float4*) na;
    const float4* nb4 = (const float4*) nb;
    float4* oa4 = (float4*) (oa + size_t(t) * n_embd);
    float4* ob4 = (float4*) (ob + size_t(t) * n_embd);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 p = v0[i], q = v1[i], r = v2[i];
        const float4 wa4 = na4[i], wb4 = nb4[i];
        oa4[i] = make_float4((a0 * p.x + a1 * q.x + a2 * r.x) * inv_a * wa4.x,
                             (a0 * p.y + a1 * q.y + a2 * r.y) * inv_a * wa4.y,
                             (a0 * p.z + a1 * q.z + a2 * r.z) * inv_a * wa4.z,
                             (a0 * p.w + a1 * q.w + a2 * r.w) * inv_a * wa4.w);
        ob4[i] = make_float4((b0 * p.x + b1 * q.x + b2 * r.x) * inv_b * wb4.x,
                             (b0 * p.y + b1 * q.y + b2 * r.y) * inv_b * wb4.y,
                             (b0 * p.z + b1 * q.z + b2 * r.z) * inv_b * wb4.z,
                             (b0 * p.w + b1 * q.w + b2 * r.w) * inv_b * wb4.w);
    }
}

__global__ void hc_write3_kernel(float* __restrict__ streams, const float* __restrict__ w_mix,
                                 const float* __restrict__ w_write, const float* __restrict__ upd_a,
                                 const float* __restrict__ upd_b, int n_embd) {
    const int n4 = n_embd >> 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int t = blockIdx.y;
    float4* v0 = (float4*) (streams + (size_t(t) * 3 + 0) * n_embd);
    float4* v1 = (float4*) (streams + (size_t(t) * 3 + 1) * n_embd);
    float4* v2 = (float4*) (streams + (size_t(t) * 3 + 2) * n_embd);
    const float4 s0 = v0[i], s1 = v1[i], s2 = v2[i];
    float4 u = ((const float4*) (upd_a + size_t(t) * n_embd))[i];
    if (upd_b) {
        const float4 ub = ((const float4*) (upd_b + size_t(t) * n_embd))[i];
        u.x += ub.x; u.y += ub.y; u.z += ub.z; u.w += ub.w;
    }
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    const float m00 = w_mix[0], m01 = w_mix[1], m02 = w_mix[2];
    const float m10 = w_mix[3], m11 = w_mix[4], m12 = w_mix[5];
    const float m20 = w_mix[6], m21 = w_mix[7], m22 = w_mix[8];
    v0[i] = make_float4(m00 * s0.x + m01 * s1.x + m02 * s2.x + ww0 * u.x,
                        m00 * s0.y + m01 * s1.y + m02 * s2.y + ww0 * u.y,
                        m00 * s0.z + m01 * s1.z + m02 * s2.z + ww0 * u.z,
                        m00 * s0.w + m01 * s1.w + m02 * s2.w + ww0 * u.w);
    v1[i] = make_float4(m10 * s0.x + m11 * s1.x + m12 * s2.x + ww1 * u.x,
                        m10 * s0.y + m11 * s1.y + m12 * s2.y + ww1 * u.y,
                        m10 * s0.z + m11 * s1.z + m12 * s2.z + ww1 * u.z,
                        m10 * s0.w + m11 * s1.w + m12 * s2.w + ww1 * u.w);
    v2[i] = make_float4(m20 * s0.x + m21 * s1.x + m22 * s2.x + ww2 * u.x,
                        m20 * s0.y + m21 * s1.y + m22 * s2.y + ww2 * u.y,
                        m20 * s0.z + m21 * s1.z + m22 * s2.z + ww2 * u.z,
                        m20 * s0.w + m21 * s1.w + m22 * s2.w + ww2 * u.w);
}

__global__ void hc_add_write3_kernel(float* __restrict__ streams, const float* __restrict__ w_write,
                                     const float* __restrict__ upd, int n_embd) {
    const int n4 = n_embd >> 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int t = blockIdx.y;
    float4* v0 = (float4*) (streams + (size_t(t) * 3 + 0) * n_embd);
    float4* v1 = (float4*) (streams + (size_t(t) * 3 + 1) * n_embd);
    float4* v2 = (float4*) (streams + (size_t(t) * 3 + 2) * n_embd);
    const float4 u = ((const float4*) (upd + size_t(t) * n_embd))[i];
    const float ww0 = w_write[0], ww1 = w_write[1], ww2 = w_write[2];
    float4 s0 = v0[i], s1 = v1[i], s2 = v2[i];
    s0.x += ww0 * u.x; s0.y += ww0 * u.y; s0.z += ww0 * u.z; s0.w += ww0 * u.w;
    s1.x += ww1 * u.x; s1.y += ww1 * u.y; s1.z += ww1 * u.z; s1.w += ww1 * u.w;
    s2.x += ww2 * u.x; s2.y += ww2 * u.y; s2.z += ww2 * u.z; s2.w += ww2 * u.w;
    v0[i] = s0; v1[i] = s1; v2[i] = s2;
}

// ---- 2. Fused Q/K/V pack + causal conv4 + SiLU ----

__device__ __forceinline__ float read_qkv(const float* __restrict__ q, const float* __restrict__ k,
                                          const float* __restrict__ v, int d_q, int d_k, int d_v,
                                          int t, int c) {
    if (c < d_q) return q[size_t(t) * d_q + c];
    if (c < d_q + d_k) return k[size_t(t) * d_k + (c - d_q)];
    return v[size_t(t) * d_v + (c - d_q - d_k)];
}

__global__ void gdp_conv4_silu_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                      const float* __restrict__ v, int d_q, int d_k, int d_v,
                                      float* __restrict__ state, const float* __restrict__ w,
                                      float* __restrict__ out, int rows,
                                      float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int channels = d_q + d_k + d_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = state + size_t(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const float w0 = w[size_t(c) * 4 + 0];
    const float w1 = w[size_t(c) * 4 + 1];
    const float w2 = w[size_t(c) * 4 + 2];
    const float w3 = w[size_t(c) * 4 + 3];
    int place = 0;
    for (int t = 0; t < rows; ++t) {
        const float x = read_qkv(q, k, v, d_q, d_k, d_v, t, c);
        const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        out[size_t(t) * channels + c] = y / (1.0f + expf(-y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (snap && (snaps & (1u << t))) {
            float* dst = snap + size_t(place++) * stride + size_t(c) * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ void gdp_conv4_silu_rows_f4_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                              const float* __restrict__ v, int d_q, int d_k, int d_v,
                                              const float* __restrict__ state, const float* __restrict__ w,
                                              float* __restrict__ out) {
    const int channels = d_q + d_k + d_v;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = c4 << 2;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const float* plane;
    int stride, off;
    if (c < d_q) { plane = q; stride = d_q; off = c; }
    else if (c < d_q + d_k) { plane = k; stride = d_k; off = c - d_q; }
    else { plane = v; stride = d_v; off = c - d_q - d_k; }

    const auto load4 = [&](int row, int slot) -> float4 {
        if (row >= 0) return *reinterpret_cast<const float4*>(plane + size_t(row) * stride + off);
        return make_float4(state[size_t(c + 0) * 3 + slot],
                           state[size_t(c + 1) * 3 + slot],
                           state[size_t(c + 2) * 3 + slot],
                           state[size_t(c + 3) * 3 + slot]);
    };
    const float4 x0 = load4(t - 3, t);
    const float4 x1 = load4(t - 2, t + 1);
    const float4 x2 = load4(t - 1, 2);
    const float4 x3 = *reinterpret_cast<const float4*>(plane + size_t(t) * stride + off);
    const float4 w0 = *reinterpret_cast<const float4*>(w + size_t(c + 0) * 4);
    const float4 w1 = *reinterpret_cast<const float4*>(w + size_t(c + 1) * 4);
    const float4 w2 = *reinterpret_cast<const float4*>(w + size_t(c + 2) * 4);
    const float4 w3 = *reinterpret_cast<const float4*>(w + size_t(c + 3) * 4);
    const float y0 = w0.x * x0.x + w0.y * x1.x + w0.z * x2.x + w0.w * x3.x;
    const float y1 = w1.x * x0.y + w1.y * x1.y + w1.z * x2.y + w1.w * x3.y;
    const float y2 = w2.x * x0.z + w2.y * x1.z + w2.z * x2.z + w2.w * x3.z;
    const float y3 = w3.x * x0.w + w3.y * x1.w + w3.z * x2.w + w3.w * x3.w;
    *reinterpret_cast<float4*>(out + size_t(t) * channels + c) = make_float4(
        y0 / (1.0f + expf(-y0)),
        y1 / (1.0f + expf(-y1)),
        y2 / (1.0f + expf(-y2)),
        y3 / (1.0f + expf(-y3)));
}

__global__ void gdp_conv4_silu_rows_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                           const float* __restrict__ v, int d_q, int d_k, int d_v,
                                           const float* __restrict__ state, const float* __restrict__ w,
                                           float* __restrict__ out) {
    const int channels = d_q + d_k + d_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const float* st = state + size_t(c) * 3;
    const float x0 = t >= 3 ? read_qkv(q, k, v, d_q, d_k, d_v, t - 3, c) : st[t];
    const float x1 = t >= 2 ? read_qkv(q, k, v, d_q, d_k, d_v, t - 2, c) : st[t + 1];
    const float x2 = t >= 1 ? read_qkv(q, k, v, d_q, d_k, d_v, t - 1, c) : st[2];
    const float x3 = read_qkv(q, k, v, d_q, d_k, d_v, t, c);
    const float* wc = w + size_t(c) * 4;
    const float y = wc[0] * x0 + wc[1] * x1 + wc[2] * x2 + wc[3] * x3;
    out[size_t(t) * channels + c] = y / (1.0f + expf(-y));
}

__global__ void gdp_conv4_tail_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                      const float* __restrict__ v, int d_q, int d_k, int d_v,
                                      float* __restrict__ state, int rows) {
    const int channels = d_q + d_k + d_v;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* st = state + size_t(c) * 3;
    // rows >= 3 when this kernel is called
    st[0] = read_qkv(q, k, v, d_q, d_k, d_v, rows - 3, c);
    st[1] = read_qkv(q, k, v, d_q, d_k, d_v, rows - 2, c);
    st[2] = read_qkv(q, k, v, d_q, d_k, d_v, rows - 1, c);
}

// ---- 3. Gated DeltaProduct (GDP) recurrence (d=128, v=64, r=3) ----

// 4 warps = 128 threads per CTA; blockIdx.x = head [0..n_head-1], blockIdx.y = col_chunk [0..7].
// Each CTA owns 8 columns of v=64 (4 warps * 2 cols/warp, 16 lanes/col, 8 d-rows/lane in registers -> 192 CTAs total
// for high SM occupancy + half register pressure, with double-buffered shared memory to use 1 barrier per token!).
__global__ void gdp_step_kernel(const float* __restrict__ mixed, const float* __restrict__ alpha,
                                const float* __restrict__ beta, const float* __restrict__ dt,
                                const float* __restrict__ a, float* __restrict__ state,
                                float* __restrict__ raw_out, int n_head, int rows, float decay_min,
                                float* __restrict__ snap, size_t stride, unsigned snaps) {
    constexpr int D = 128;
    constexpr int V = 64;
    constexpr int R = 3;
    constexpr int COLS_PER_WARP = 2;
    constexpr int LANES_PER_COL = WARP / COLS_PER_WARP;  // 16
    constexpr int ROWS_PER_LANE = D / LANES_PER_COL;     // 8
    constexpr float Q_SCALE = 0.08838834764831844f;      // 1 / sqrt(128)
    constexpr float L2_EPS = 1e-6f;

    __shared__ float sq[2][D];
    __shared__ float sk[2][R][D];
    __shared__ float sg0[2];
    __shared__ float sbeta[2][R];

    const int h = blockIdx.x;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int col_in_warp = lane / LANES_PER_COL;
    const int lane_in_col = lane - col_in_warp * LANES_PER_COL;
    const int col = (blockIdx.y * 4 + warp) * COLS_PER_WARP + col_in_warp;

    const size_t tok_stride = size_t(n_head) * (D + R * (D + V));
    const size_t k_off = size_t(n_head) * D;
    const size_t v_off = size_t(n_head) * D * (1 + R);

    float* head_state = state + (size_t(h) * V + col) * D;
    float s_reg[ROWS_PER_LANE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        s_reg[r] = head_state[r * LANES_PER_COL + lane_in_col];
    }

    const float dt_h = dt[h];
    const float a_h = a[h];
    int place = 0;

    for (int t = 0; t < rows; ++t) {
        const int buf = t & 1;
        const float* mt = mixed + size_t(t) * tok_stride;
        // All 4 warps cooperate to load and L2-normalize q (warp 0) and k[0..2] (warps 1..3)
        // Each lane loads 4 consecutive floats (float4) -> 32 lanes * 4 = 128 floats!
        {
            const float* src = (warp == 0)
                                   ? (mt + size_t(h) * D)
                                   : (mt + k_off + size_t((warp - 1) * n_head + h) * D);
            const float4 x = ((const float4*) src)[lane];
            float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
            ss = warp_sum(ss);
            const float inv = rsqrtf(ss + L2_EPS);
            float* dst = (warp == 0) ? sq[buf] : sk[buf][warp - 1];
            ((float4*) dst)[lane] = make_float4(x.x * inv, x.y * inv, x.z * inv, x.w * inv);
        }
        if (warp == 0 && lane == 0) {
            const float xa = alpha[size_t(t) * n_head + h] + dt_h;
            const float sp = xa > 20.0f ? xa : log1pf(expf(xa));
            float g_log = sp * a_h;
            if (decay_min < 0.0f) g_log = fminf(fmaxf(g_log, decay_min), 0.0f);
            sg0[buf] = expf(g_log);
            const float* bt = beta + size_t(t) * (R * n_head) + h;
#pragma unroll
            for (int m = 0; m < R; ++m) {
                sbeta[buf][m] = 1.0f / (1.0f + expf(-bt[m * n_head]));
            }
        }
        __syncthreads();

        const float g0 = sg0[buf];
        const float* vt_base = mt + v_off + size_t(h) * V;

        // Householder updates m = 0, 1, 2
#pragma unroll
        for (int m = 0; m < R; ++m) {
            const float gm = (m == 0) ? g0 : 1.0f;
            const float bm = sbeta[buf][m];
            const float* km = sk[buf][m];
            const float v_col = vt_base[size_t(m * n_head) * V + col];

            float k_reg[ROWS_PER_LANE];
            float kv_part = 0.0f;
#pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                const int i = r * LANES_PER_COL + lane_in_col;
                k_reg[r] = km[i];
                kv_part += s_reg[r] * k_reg[r];
            }
#pragma unroll
            for (int o = LANES_PER_COL / 2; o > 0; o >>= 1)
                kv_part += __shfl_xor_sync(0xffffffffu, kv_part, o, WARP);

            const float delta_col = (v_col - gm * kv_part) * bm;

            if (m < R - 1) {
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    s_reg[r] = gm * s_reg[r] + k_reg[r] * delta_col;
                }
            } else {
                float attn_part = 0.0f;
#pragma unroll
                for (int r = 0; r < ROWS_PER_LANE; ++r) {
                    const int i = r * LANES_PER_COL + lane_in_col;
                    s_reg[r] = s_reg[r] + k_reg[r] * delta_col;   // gm == 1.0f
                    attn_part += s_reg[r] * sq[buf][i];
                }
#pragma unroll
                for (int o = LANES_PER_COL / 2; o > 0; o >>= 1)
                    attn_part += __shfl_xor_sync(0xffffffffu, attn_part, o, WARP);
                if (lane_in_col == 0) {
                    raw_out[(size_t(t) * n_head + h) * V + col] = attn_part * Q_SCALE;
                }
            }
        }

        if (snap && (snaps & (1u << t))) {
            float* dst = snap + size_t(place++) * stride + (size_t(h) * V + col) * D;
#pragma unroll
            for (int r = 0; r < ROWS_PER_LANE; ++r) {
                dst[r * LANES_PER_COL + lane_in_col] = s_reg[r];
            }
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_LANE; ++r) {
        head_state[r * LANES_PER_COL + lane_in_col] = s_reg[r];
    }
}

// Per-head SiLU gate + RMSNorm(v_dim=64) * ssm_norm[h*64 + j], 2 warps (64 threads) per (token, head)
__global__ void gdp_gate_norm_kernel(const float* __restrict__ raw_out, const float* __restrict__ gate,
                                     const float* __restrict__ o_norm, float* __restrict__ out,
                                     int n_head, float eps) {
    constexpr int V = 64;
    __shared__ float part[2];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int j = threadIdx.x;
    const size_t idx = (size_t(t) * n_head + h) * V + j;
    const float g = gate[idx];
    const float val = raw_out[idx] * (g / (1.0f + expf(-g)));
    float ss = warp_sum(val * val);
    if ((j & 31) == 0) part[j >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((part[0] + part[1]) / float(V) + eps);
    out[idx] = val * inv * o_norm[h * V + j];
}

// ---- 3b. Ampere+ (sm_80) Dual-BF16 Tensor Core Chunked GDP (C_TOK=16 -> C=48 micro-steps, D=128, V_TILE=16) ----

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_f16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
#endif

template <int R, int C>
struct F16Mat {
    static constexpr int STRIDE = C + 8;   // +8 half padding avoids shared-memory bank conflicts
    uint16_t data[R * STRIDE];

    __device__ __forceinline__ void store(int r, int c, float x) {
        const __half h = __float2half_rn(x);
        data[r * STRIDE + c] = *reinterpret_cast<const uint16_t*>(&h);
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const __half2 h = __floats2half2_rn(x.x, x.y);
        *reinterpret_cast<uint32_t*>(data + r * STRIDE + c) = *reinterpret_cast<const uint32_t*>(&h);
    }

    __device__ __forceinline__ float load_f32(int r, int c) const {
        return __half2float(*reinterpret_cast<const __half*>(&data[r * STRIDE + c]));
    }
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool TRANS, int R, int C>
__device__ __forceinline__ void load_a_f16(const uint16_t* data, int r0, int k0, int lane, uint32_t a[4]) {
    constexpr int ST = F16Mat<R, C>::STRIDE;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    if constexpr (!TRANS) {
        const int r_a = r0 + gid, r_b = r_a + 8;
        const int c_a = k0 + 2 * tid, c_b = c_a + 8;
        a[0] = *reinterpret_cast<const uint32_t*>(data + r_a * ST + c_a);
        a[1] = *reinterpret_cast<const uint32_t*>(data + r_b * ST + c_a);
        a[2] = *reinterpret_cast<const uint32_t*>(data + r_a * ST + c_b);
        a[3] = *reinterpret_cast<const uint32_t*>(data + r_b * ST + c_b);
    } else {
        const int c_a = r0 + gid, c_b = c_a + 8;
        const int k_a = k0 + 2 * tid, k_b = k_a + 8;
        a[0] = uint32_t(data[k_a * ST + c_a]) | (uint32_t(data[(k_a + 1) * ST + c_a]) << 16);
        a[1] = uint32_t(data[k_a * ST + c_b]) | (uint32_t(data[(k_a + 1) * ST + c_b]) << 16);
        a[2] = uint32_t(data[k_b * ST + c_a]) | (uint32_t(data[(k_b + 1) * ST + c_a]) << 16);
        a[3] = uint32_t(data[k_b * ST + c_b]) | (uint32_t(data[(k_b + 1) * ST + c_b]) << 16);
    }
}

template <bool TRANS, int R, int C>
__device__ __forceinline__ void load_b_f16(const uint16_t* data, int c0, int k0, int lane, uint32_t b[2]) {
    constexpr int ST = F16Mat<R, C>::STRIDE;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    if constexpr (!TRANS) {
        const int row = c0 + gid;
        const int k_a = k0 + 2 * tid, k_b = k_a + 8;
        b[0] = *reinterpret_cast<const uint32_t*>(data + row * ST + k_a);
        b[1] = *reinterpret_cast<const uint32_t*>(data + row * ST + k_b);
    } else {
        const int col = c0 + gid;
        const int k_a = k0 + 2 * tid, k_b = k_a + 8;
        b[0] = uint32_t(data[k_a * ST + col]) | (uint32_t(data[(k_a + 1) * ST + col]) << 16);
        b[1] = uint32_t(data[k_b * ST + col]) | (uint32_t(data[(k_b + 1) * ST + col]) << 16);
    }
}

template <int K, bool TA, bool TB, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void f16_mma(float d[4], const F16Mat<AR, AC>& A, const F16Mat<BR, BC>& B,
                                        int r0, int c0, int lane) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        uint32_t a[4], b[2];
        load_a_f16<TA, AR, AC>(A.data, r0, k, lane, a);
        load_b_f16<TB, BR, BC>(B.data, c0, k, lane, b);
        mma_m16n8k16_f16(d, a, b);
    }
}
#endif

// ~42 KiB total shared memory -> 2 CTAs/SM on Ampere sm_86 (2x occupancy + 3x fewer MMAs vs dual-BF16)!
struct alignas(128) GdpMmaSmem {
    F16Mat<16, 128> q;
    F16Mat<48, 128> k;
    F16Mat<16, 48> p;
    F16Mat<48, 48> inv;
    F16Mat<48, 16> delta;
    union {
        F16Mat<128, 16> state;
        F16Mat<48, 16> solved;
    } scr;
    float lower[48 * 48];
    float base_out[16 * 16];
    float prefix[48];
    float exp_p[48];
    float inv_exp_p[48];
    float beta[48];
};

__global__ void __launch_bounds__(256, 2)
gdp_chunk_mma_kernel(const float* __restrict__ mixed, const float* __restrict__ alpha,
                     const float* __restrict__ beta, const float* __restrict__ dt,
                     const float* __restrict__ a, float* __restrict__ state,
                     float* __restrict__ raw_out, int n_head, int rows, float decay_min) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 128;
    constexpr int V_FULL = 64;
    constexpr int V = 16;
    constexpr int R = 3;
    constexpr int C_TOK = 16;
    constexpr int C = C_TOK * R;   // 48
    constexpr int WARPS = 8;
    constexpr float Q_SCALE = 0.08838834764831844f;   // 1 / sqrt(128)
    constexpr float L2_EPS = 1e-6f;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    GdpMmaSmem& s = *reinterpret_cast<GdpMmaSmem*>(smem_raw);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;

    const int slice = blockIdx.x & 3;        // 0..3 -> 16 cols of V_FULL=64
    const int h = blockIdx.x >> 2;           // 0..n_head-1
    const int v0 = slice * V;

    const size_t tok_stride = size_t(n_head) * (D + R * (D + V_FULL));
    const size_t k_off = size_t(n_head) * D;
    const size_t v_off = size_t(n_head) * D * (1 + R);

    // State [D=128, V=16] = 16 tiles of 16x8 -> 2 tiles per warp in FP32 registers!
    float st[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ti = warp + j * WARPS;
        const int r0 = (ti >> 1) * 16;
        const int c0 = (ti & 1) * 8;
        const int r_a = r0 + gid, r_b = r_a + 8;
        const int c_a = c0 + 2 * tid_g, c_b = c_a + 1;
        st[j][0] = state[(size_t(h) * V_FULL + v0 + c_a) * D + r_a];
        st[j][1] = state[(size_t(h) * V_FULL + v0 + c_b) * D + r_a];
        st[j][2] = state[(size_t(h) * V_FULL + v0 + c_a) * D + r_b];
        st[j][3] = state[(size_t(h) * V_FULL + v0 + c_b) * D + r_b];
    }

    const float dt_h = dt[h];
    const float a_h = a[h];

    for (int t0 = 0; t0 < rows; t0 += C_TOK) {
        const int valid_tok = min(C_TOK, rows - t0);
        const int valid_u = valid_tok * R;

        // 1a. Load & L2-normalize q[0..15] at unit norm into s.q (apply Q_SCALE at final FP32 output write for 10x better FP16 dynamic range!)
        for (int t = warp; t < C_TOK; t += WARPS) {
            float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < valid_tok) {
                const float* src = mixed + size_t(t0 + t) * tok_stride + size_t(h) * D;
                x = reinterpret_cast<const float4*>(src)[lane];
                float ss = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
                const float inv = rsqrtf(ss + L2_EPS);
                x.x *= inv; x.y *= inv; x.z *= inv; x.w *= inv;
            }
            s.q.store2(t, 4 * lane, make_float2(x.x, x.y));
            s.q.store2(t, 4 * lane + 2, make_float2(x.z, x.w));
        }
        // 1b. Load & L2-normalize k[0..47] (u = 3*t + m) into s.k
        for (int u = warp; u < C; u += WARPS) {
            float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
            if (u < valid_u) {
                const int t = u / R, m = u - t * R;
                const float* src = mixed + size_t(t0 + t) * tok_stride + k_off + size_t(m * n_head + h) * D;
                x = reinterpret_cast<const float4*>(src)[lane];
                float ss = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
                const float inv = rsqrtf(ss + L2_EPS);
                x.x *= inv; x.y *= inv; x.z *= inv; x.w *= inv;
            }
            s.k.store2(u, 4 * lane, make_float2(x.x, x.y));
            s.k.store2(u, 4 * lane + 2, make_float2(x.z, x.w));
        }
        // 1c. Prefix log-decay, exp_p, inv_exp_p & beta (warp 0)
        if (warp == 0) {
            float g_tok = 0.f;
            if (lane < valid_tok) {
                const float xa = alpha[size_t(t0 + lane) * n_head + h] + dt_h;
                const float sp = xa > 20.0f ? xa : log1pf(expf(xa));
                g_tok = sp * a_h;
                if (decay_min < 0.0f) g_tok = fminf(fmaxf(g_tok, decay_min), 0.0f);
            }
#pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, g_tok, off, 32);
                if (lane >= off && lane < 16) g_tok += prev;
            }
            if (lane < C_TOK) {
                const float ep = expf(g_tok);
                const float iep = (g_tok > -60.0f) ? expf(-g_tok) : 0.0f;
                s.prefix[lane * 3 + 0] = g_tok; s.prefix[lane * 3 + 1] = g_tok; s.prefix[lane * 3 + 2] = g_tok;
                s.exp_p[lane * 3 + 0] = ep;     s.exp_p[lane * 3 + 1] = ep;     s.exp_p[lane * 3 + 2] = ep;
                s.inv_exp_p[lane * 3 + 0] = iep; s.inv_exp_p[lane * 3 + 1] = iep; s.inv_exp_p[lane * 3 + 2] = iep;
            }
            for (int u = lane; u < C; u += 32) {
                float bv = 0.f;
                if (u < valid_u) {
                    const int t = u / R, m = u - t * R;
                    const float b_raw = beta[size_t(t0 + t) * (R * n_head) + size_t(m * n_head + h)];
                    bv = 1.0f / (1.0f + expf(-b_raw));
                }
                s.beta[u] = bv;
            }
        }
        // 1d. Write current state [128, 16] into s.scr.state (FP16)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ti = warp + j * WARPS;
            const int r0 = (ti >> 1) * 16, c0 = (ti & 1) * 8;
            s.scr.state.store2(r0 + gid, c0 + 2 * tid_g, make_float2(st[j][0], st[j][1]));
            s.scr.state.store2(r0 + gid + 8, c0 + 2 * tid_g, make_float2(st[j][2], st[j][3]));
        }
        __syncthreads();

        const bool fast_exp = (s.prefix[valid_u - 1] > -60.0f);
        auto rel_dec = [&](int u, int w) -> float {
            return fast_exp ? (s.exp_p[u] * s.inv_exp_p[w]) : expf(s.prefix[u] - s.prefix[w]);
        };

        // 2a. K@K^T -> s.lower (skip strictly upper tiles c0 >= r0 + 16 -> 12 active tiles)
        for (int ti = warp; ti < 18; ti += WARPS) {
            const int r0 = (ti / 6) * 16, c0 = (ti % 6) * 8;
            if (c0 >= r0 + 16) continue;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            f16_mma<D, false, false>(acc, s.k, s.k, r0, c0, lane);
            const int rr0 = r0 + gid, rr1 = rr0 + 8;
            const int cc0 = c0 + 2 * tid_g, cc1 = cc0 + 1;
            const float b_r0 = s.beta[rr0], b_r1 = s.beta[rr1];
            if (cc0 < rr0) s.lower[rr0 * C + cc0] = (rr0 < valid_u) ? acc[0] * rel_dec(rr0, cc0) * b_r0 : 0.f;
            if (cc1 < rr0) s.lower[rr0 * C + cc1] = (rr0 < valid_u) ? acc[1] * rel_dec(rr0, cc1) * b_r0 : 0.f;
            if (cc0 < rr1) s.lower[rr1 * C + cc0] = (rr1 < valid_u) ? acc[2] * rel_dec(rr1, cc0) * b_r1 : 0.f;
            if (cc1 < rr1) s.lower[rr1 * C + cc1] = (rr1 < valid_u) ? acc[3] * rel_dec(rr1, cc1) * b_r1 : 0.f;
        }
        // 2b. Q@K^T (6 tiles) + K@S (6 tiles) + Q@S (2 tiles) = 14 tiles across 8 warps
        for (int ti = warp; ti < 14; ti += WARPS) {
            if (ti < 6) {
                const int c0 = ti * 8;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                f16_mma<D, false, false>(acc, s.q, s.k, 0, c0, lane);
                const int t_a = gid, t_b = gid + 8;
                const int w0 = c0 + 2 * tid_g, w1 = w0 + 1;
                const int ua = t_a * 3 + 2, ub = t_b * 3 + 2;
                const float p00 = (t_a < valid_tok && w0 <= ua) ? acc[0] * rel_dec(ua, w0) : 0.f;
                const float p01 = (t_a < valid_tok && w1 <= ua) ? acc[1] * rel_dec(ua, w1) : 0.f;
                const float p10 = (t_b < valid_tok && w0 <= ub) ? acc[2] * rel_dec(ub, w0) : 0.f;
                const float p11 = (t_b < valid_tok && w1 <= ub) ? acc[3] * rel_dec(ub, w1) : 0.f;
                s.p.store2(t_a, w0, make_float2(p00, p01));
                s.p.store2(t_b, w0, make_float2(p10, p11));
            } else if (ti < 12) {
                const int kti = ti - 6;
                const int r0 = (kti >> 1) * 16, c0 = (kti & 1) * 8;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                f16_mma<D, false, true>(acc, s.k, s.scr.state, r0, c0, lane);
                const int u_a = r0 + gid, u_b = u_a + 8;
                const int vc0 = c0 + 2 * tid_g, vc1 = vc0 + 1;
                float d00 = 0.f, d01 = 0.f, d10 = 0.f, d11 = 0.f;
                if (u_a < valid_u) {
                    const int ta = u_a / R, ma = u_a - ta * R;
                    const float* vp = mixed + size_t(t0 + ta) * tok_stride + v_off + size_t(ma * n_head + h) * V_FULL + v0;
                    const float dec = s.exp_p[u_a], bv = s.beta[u_a];
                    d00 = bv * (vp[vc0] - dec * acc[0]);
                    d01 = bv * (vp[vc1] - dec * acc[1]);
                }
                if (u_b < valid_u) {
                    const int tb = u_b / R, mb = u_b - tb * R;
                    const float* vp = mixed + size_t(t0 + tb) * tok_stride + v_off + size_t(mb * n_head + h) * V_FULL + v0;
                    const float dec = s.exp_p[u_b], bv = s.beta[u_b];
                    d10 = bv * (vp[vc0] - dec * acc[2]);
                    d11 = bv * (vp[vc1] - dec * acc[3]);
                }
                s.delta.store2(u_a, vc0, make_float2(d00, d01));
                s.delta.store2(u_b, vc0, make_float2(d10, d11));
            } else {
                const int c0 = (ti - 12) * 8;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                f16_mma<D, false, true>(acc, s.q, s.scr.state, 0, c0, lane);
                const int t_a = gid, t_b = gid + 8;
                const int vc0 = c0 + 2 * tid_g, vc1 = vc0 + 1;
                const float dec_a = s.exp_p[t_a * 3 + 2];
                const float dec_b = s.exp_p[t_b * 3 + 2];
                s.base_out[t_a * V + vc0] = dec_a * acc[0];
                s.base_out[t_a * V + vc1] = dec_a * acc[1];
                s.base_out[t_b * V + vc0] = dec_b * acc[2];
                s.base_out[t_b * V + vc1] = dec_b * acc[3];
            }
        }
        __syncthreads();

        // 3. Invert (I + L)^{-1} by exact FP32 forward substitution (48 rows, 6 rows/warp)
        for (int row = warp; row < C; row += WARPS) {
            float x0 = (lane == row) ? 1.f : (lane < row ? -s.lower[row * C + lane] : 0.f);
            float x1 = (lane + 32 == row) ? 1.f : ((lane + 32 < row && lane + 32 < C) ? -s.lower[row * C + lane + 32] : 0.f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffffu, pivot < 32 ? x0 : x1, pivot & 31, 32);
                if (lane < pivot) x0 -= xp * s.lower[pivot * C + lane];
                if (lane + 32 < pivot) x1 -= xp * s.lower[pivot * C + lane + 32];
            }
            s.inv.store(row, lane, x0);
            if (lane + 32 < C) s.inv.store(row, lane + 32, x1);
        }
        __syncthreads();

        // 4. solved = inv @ delta (48x48 @ 48x16 = 6 tiles of 16x8) -> s.scr.solved
        if (warp < 6) {
            const int r0 = (warp >> 1) * 16, c0 = (warp & 1) * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            f16_mma<C, false, true>(acc, s.inv, s.delta, r0, c0, lane);
            s.scr.solved.store2(r0 + gid, c0 + 2 * tid_g, make_float2(acc[0], acc[1]));
            s.scr.solved.store2(r0 + gid + 8, c0 + 2 * tid_g, make_float2(acc[2], acc[3]));
        }
        __syncthreads();

        // 5a. Output = base_out + p @ solved (16x48 @ 48x16 = 2 tiles of 16x8)
        if (warp < 2) {
            const int c0 = warp * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            f16_mma<C, false, true>(acc, s.p, s.scr.solved, 0, c0, lane);
            const int t_a = gid, t_b = gid + 8;
            const int vc0 = c0 + 2 * tid_g, vc1 = vc0 + 1;
            if (t_a < valid_tok) {
                float* dst = raw_out + (size_t(t0 + t_a) * n_head + h) * V_FULL + v0;
                dst[vc0] = (s.base_out[t_a * V + vc0] + acc[0]) * Q_SCALE;
                dst[vc1] = (s.base_out[t_a * V + vc1] + acc[1]) * Q_SCALE;
            }
            if (t_b < valid_tok) {
                float* dst = raw_out + (size_t(t0 + t_b) * n_head + h) * V_FULL + v0;
                dst[vc0] = (s.base_out[t_b * V + vc0] + acc[2]) * Q_SCALE;
                dst[vc1] = (s.base_out[t_b * V + vc1] + acc[3]) * Q_SCALE;
            }
        }
        // 5b. Scale solved by exp(G[end] - G[u]) into s.delta for state update
        const float dec_end = s.exp_p[valid_u - 1];
        for (int i = tid; i < C * V; i += 256) {
            const int u = i >> 4, vc = i & 15;
            const float val = (u < valid_u) ? s.scr.solved.load_f32(u, vc) * rel_dec(valid_u - 1, u) : 0.f;
            s.delta.store(u, vc, val);
        }
        __syncthreads();

        // 6. State update: S = exp(g_end) * S + K^T @ delta_end (128x48 @ 48x16 = 16 tiles, 2/warp)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ti = warp + j * WARPS;
            const int r0 = (ti >> 1) * 16, c0 = (ti & 1) * 8;
            st[j][0] *= dec_end;
            st[j][1] *= dec_end;
            st[j][2] *= dec_end;
            st[j][3] *= dec_end;
            f16_mma<C, true, true>(st[j], s.k, s.delta, r0, c0, lane);
        }
        __syncthreads();
    }

    // Store final state [D=128, V=16] back to global memory
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ti = warp + j * WARPS;
        const int r0 = (ti >> 1) * 16, c0 = (ti & 1) * 8;
        const int r_a = r0 + gid, r_b = r_a + 8;
        const int c_a = c0 + 2 * tid_g, c_b = c_a + 1;
        state[(size_t(h) * V_FULL + v0 + c_a) * D + r_a] = st[j][0];
        state[(size_t(h) * V_FULL + v0 + c_b) * D + r_a] = st[j][1];
        state[(size_t(h) * V_FULL + v0 + c_a) * D + r_b] = st[j][2];
        state[(size_t(h) * V_FULL + v0 + c_b) * D + r_b] = st[j][3];
    }
#else
    (void) mixed; (void) alpha; (void) beta; (void) dt; (void) a; (void) state;
    (void) raw_out; (void) n_head; (void) rows; (void) decay_min;
#endif
}

// ---- 3c. 2-Stage Parallel WY Tensor Core GDP (eliminates 4x redundant L2-norm, K@K^T, Q@K^T, & 48x48 inversion!) ----

constexpr size_t kWyKChunkElems = size_t(48) * 128;   // K_norm[48,128] uint16 (12288 B)
constexpr size_t kWyVChunkBytes = 16 * 128 * 2 + 16 * 48 * 2 + 48 * 48 * 2 + 116 * 4;   // 10704 B (16B-aligned)

struct alignas(128) GdpWyPrepSmem {
    F16Mat<16, 128> q;
    F16Mat<48, 128> k;
    float lower[48 * 48];
    float prefix[48];
    float exp_p[48];
    float inv_exp_p[48];
    float beta[48];
};

struct alignas(128) GdpWyScanSmem {
    F16Mat<48, 128> k;
    F16Mat<16, 128> q;
    F16Mat<16, 48> p;
    F16Mat<48, 48> inv;
    F16Mat<48, 16> delta;
    union {
        F16Mat<128, 16> state;
        F16Mat<48, 16> solved;
    } scr;
    float base_out[16 * 16];
    float exp_p_tok[16];
    float rel_dec_end[48];
    float beta[48];
};

__global__ void __launch_bounds__(256, 3)
gdp_wy_prep_kernel(const float* __restrict__ mixed, const float* __restrict__ alpha,
                   const float* __restrict__ beta, const float* __restrict__ dt,
                   const float* __restrict__ a, uint16_t* __restrict__ wy_k,
                   uint8_t* __restrict__ wy_v, int n_head, int rows, int n_chunks, float decay_min) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 128;
    constexpr int V_FULL = 64;
    constexpr int R = 3;
    constexpr int C_TOK = 16;
    constexpr int C = C_TOK * R;   // 48
    constexpr int WARPS = 8;
    constexpr float L2_EPS = 1e-6f;

    extern __shared__ __align__(128) unsigned char smem_raw[];
    GdpWyPrepSmem& s = *reinterpret_cast<GdpWyPrepSmem*>(smem_raw);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;

    const int h = blockIdx.x;
    const int ch = blockIdx.y;
    const int t0 = ch * C_TOK;
    const int valid_tok = min(C_TOK, rows - t0);
    const int valid_u = valid_tok * R;

    const size_t idx = size_t(h) * size_t(n_chunks) + size_t(ch);
    uint16_t* const k_out = wy_k + idx * kWyKChunkElems;
    uint8_t* const v_base = wy_v + idx * kWyVChunkBytes;
    uint16_t* const q_out = reinterpret_cast<uint16_t*>(v_base);
    uint16_t* const p_out = reinterpret_cast<uint16_t*>(v_base + 16 * 128 * 2);
    uint16_t* const inv_out = reinterpret_cast<uint16_t*>(v_base + 16 * 128 * 2 + 16 * 48 * 2);
    float* const meta_out = reinterpret_cast<float*>(v_base + 16 * 128 * 2 + 16 * 48 * 2 + 48 * 48 * 2);

    const size_t tok_stride = size_t(n_head) * (D + R * (D + V_FULL));
    const size_t k_off = size_t(n_head) * D;

    // 1a. Load & L2-normalize q[0..15] into s.q and global q_out
    for (int t = warp; t < C_TOK; t += WARPS) {
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < valid_tok) {
            const float* src = mixed + size_t(t0 + t) * tok_stride + size_t(h) * D;
            x = reinterpret_cast<const float4*>(src)[lane];
            float ss = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
            const float inv = rsqrtf(ss + L2_EPS);
            x.x *= inv; x.y *= inv; x.z *= inv; x.w *= inv;
        }
        const __half2 h01 = __floats2half2_rn(x.x, x.y);
        const __half2 h23 = __floats2half2_rn(x.z, x.w);
        const uint2 pack = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                      *reinterpret_cast<const uint32_t*>(&h23));
        *reinterpret_cast<uint2*>(&s.q.data[t * F16Mat<16, 128>::STRIDE + 4 * lane]) = pack;
        *reinterpret_cast<uint2*>(&q_out[t * D + 4 * lane]) = pack;
    }
    // 1b. Load & L2-normalize k[0..47] into s.k and global k_out
    for (int u = warp; u < C; u += WARPS) {
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (u < valid_u) {
            const int t = u / R, m = u - t * R;
            const float* src = mixed + size_t(t0 + t) * tok_stride + k_off + size_t(m * n_head + h) * D;
            x = reinterpret_cast<const float4*>(src)[lane];
            float ss = warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
            const float inv = rsqrtf(ss + L2_EPS);
            x.x *= inv; x.y *= inv; x.z *= inv; x.w *= inv;
        }
        const __half2 h01 = __floats2half2_rn(x.x, x.y);
        const __half2 h23 = __floats2half2_rn(x.z, x.w);
        const uint2 pack = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                      *reinterpret_cast<const uint32_t*>(&h23));
        *reinterpret_cast<uint2*>(&s.k.data[u * F16Mat<48, 128>::STRIDE + 4 * lane]) = pack;
        *reinterpret_cast<uint2*>(&k_out[u * D + 4 * lane]) = pack;
    }
    // 1c. Prefix log-decay, exp_p, inv_exp_p, beta (warp 0)
    if (warp == 0) {
        const float dt_h = dt[h], a_h = a[h];
        float g_tok = 0.f;
        if (lane < valid_tok) {
            const float xa = alpha[size_t(t0 + lane) * n_head + h] + dt_h;
            const float sp = xa > 20.0f ? xa : log1pf(expf(xa));
            g_tok = sp * a_h;
            if (decay_min < 0.0f) g_tok = fminf(fmaxf(g_tok, decay_min), 0.0f);
        }
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, g_tok, off, 32);
            if (lane >= off && lane < 16) g_tok += prev;
        }
        if (lane < C_TOK) {
            const float ep = expf(g_tok);
            const float iep = (g_tok > -60.0f) ? expf(-g_tok) : 0.0f;
            s.prefix[lane * 3 + 0] = g_tok; s.prefix[lane * 3 + 1] = g_tok; s.prefix[lane * 3 + 2] = g_tok;
            s.exp_p[lane * 3 + 0] = ep;     s.exp_p[lane * 3 + 1] = ep;     s.exp_p[lane * 3 + 2] = ep;
            s.inv_exp_p[lane * 3 + 0] = iep; s.inv_exp_p[lane * 3 + 1] = iep; s.inv_exp_p[lane * 3 + 2] = iep;
            meta_out[lane] = ep;
        }
        for (int u = lane; u < C; u += 32) {
            float bv = 0.f;
            if (u < valid_u) {
                const int t = u / R, m = u - t * R;
                const float b_raw = beta[size_t(t0 + t) * (R * n_head) + size_t(m * n_head + h)];
                bv = 1.0f / (1.0f + expf(-b_raw));
            }
            s.beta[u] = bv;
            meta_out[64 + u] = bv;
        }
    }
    __syncthreads();

    const bool fast_exp = (s.prefix[valid_u - 1] > -60.0f);
    auto rel_dec = [&](int u, int w) -> float {
        return fast_exp ? (s.exp_p[u] * s.inv_exp_p[w]) : expf(s.prefix[u] - s.prefix[w]);
    };
    if (tid < C) meta_out[16 + tid] = (tid < valid_u) ? rel_dec(valid_u - 1, tid) : 0.f;
    if (tid == 0) meta_out[112] = s.exp_p[valid_u - 1];

    // 2. K@K^T -> s.lower (12 active tiles) + Q@K^T -> p_out (6 tiles) across 8 warps
    for (int ti = warp; ti < 18; ti += WARPS) {
        const int r0 = (ti / 6) * 16, c0 = (ti % 6) * 8;
        if (c0 >= r0 + 16) continue;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        f16_mma<D, false, false>(acc, s.k, s.k, r0, c0, lane);
        const int rr0 = r0 + gid, rr1 = rr0 + 8;
        const int cc0 = c0 + 2 * tid_g, cc1 = cc0 + 1;
        const float b_r0 = s.beta[rr0], b_r1 = s.beta[rr1];
        if (cc0 < rr0) s.lower[rr0 * C + cc0] = (rr0 < valid_u) ? acc[0] * rel_dec(rr0, cc0) * b_r0 : 0.f;
        if (cc1 < rr0) s.lower[rr0 * C + cc1] = (rr0 < valid_u) ? acc[1] * rel_dec(rr0, cc1) * b_r0 : 0.f;
        if (cc0 < rr1) s.lower[rr1 * C + cc0] = (rr1 < valid_u) ? acc[2] * rel_dec(rr1, cc0) * b_r1 : 0.f;
        if (cc1 < rr1) s.lower[rr1 * C + cc1] = (rr1 < valid_u) ? acc[3] * rel_dec(rr1, cc1) * b_r1 : 0.f;
    }
    if (warp < 6) {
        const int c0 = warp * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        f16_mma<D, false, false>(acc, s.q, s.k, 0, c0, lane);
        const int t_a = gid, t_b = gid + 8;
        const int w0 = c0 + 2 * tid_g, w1 = w0 + 1;
        const int ua = t_a * 3 + 2, ub = t_b * 3 + 2;
        const float p00 = (t_a < valid_tok && w0 <= ua) ? acc[0] * rel_dec(ua, w0) : 0.f;
        const float p01 = (t_a < valid_tok && w1 <= ua) ? acc[1] * rel_dec(ua, w1) : 0.f;
        const float p10 = (t_b < valid_tok && w0 <= ub) ? acc[2] * rel_dec(ub, w0) : 0.f;
        const float p11 = (t_b < valid_tok && w1 <= ub) ? acc[3] * rel_dec(ub, w1) : 0.f;
        const __half2 hp0 = __floats2half2_rn(p00, p01);
        const __half2 hp1 = __floats2half2_rn(p10, p11);
        *reinterpret_cast<uint32_t*>(&p_out[t_a * C + w0]) = *reinterpret_cast<const uint32_t*>(&hp0);
        *reinterpret_cast<uint32_t*>(&p_out[t_b * C + w0]) = *reinterpret_cast<const uint32_t*>(&hp1);
    }
    __syncthreads();

    // 3. Exact FP32 forward substitution for inv = (I + L)^{-1} (48 rows, 6 rows/warp) -> global inv_out
    for (int row = warp; row < C; row += WARPS) {
        float x0 = (lane == row) ? 1.f : (lane < row ? -s.lower[row * C + lane] : 0.f);
        float x1 = (lane + 32 == row) ? 1.f : ((lane + 32 < row && lane + 32 < C) ? -s.lower[row * C + lane + 32] : 0.f);
        for (int pivot = row - 1; pivot > 0; --pivot) {
            const float xp = __shfl_sync(0xffffffffu, pivot < 32 ? x0 : x1, pivot & 31, 32);
            if (lane < pivot) x0 -= xp * s.lower[pivot * C + lane];
            if (lane + 32 < pivot) x1 -= xp * s.lower[pivot * C + lane + 32];
        }
        inv_out[row * C + lane] = __half_as_ushort(__float2half_rn(x0));
        if (lane + 32 < C) inv_out[row * C + lane + 32] = __half_as_ushort(__float2half_rn(x1));
    }
#else
    (void) mixed; (void) alpha; (void) beta; (void) dt; (void) a;
    (void) wy_k; (void) wy_v; (void) n_head; (void) rows; (void) n_chunks; (void) decay_min;
#endif
}

__global__ void __launch_bounds__(256, 2)
gdp_wy_scan_kernel(const float* __restrict__ mixed, const uint16_t* __restrict__ wy_k,
                   const uint8_t* __restrict__ wy_v, float* __restrict__ state, float* __restrict__ raw_out,
                   int n_head, int rows, int n_chunks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D = 128;
    constexpr int V_FULL = 64;
    constexpr int V = 16;
    constexpr int R = 3;
    constexpr int C_TOK = 16;
    constexpr int C = C_TOK * R;   // 48
    constexpr int WARPS = 8;
    constexpr float Q_SCALE = 0.08838834764831844f;   // 1 / sqrt(128)

    extern __shared__ __align__(128) unsigned char smem_raw[];
    GdpWyScanSmem& s = *reinterpret_cast<GdpWyScanSmem*>(smem_raw);

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;

    const int slice = blockIdx.x & 3;
    const int h = blockIdx.x >> 2;
    const int v0 = slice * V;
    const size_t tok_stride = size_t(n_head) * (D + R * (D + V_FULL));
    const size_t v_off = size_t(n_head) * D * (1 + R);

    float st[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ti = warp + j * WARPS;
        const int r0 = (ti >> 1) * 16, c0 = (ti & 1) * 8;
        const int r_a = r0 + gid, r_b = r_a + 8;
        const int c_a = c0 + 2 * tid_g, c_b = c_a + 1;
        st[j][0] = state[(size_t(h) * V_FULL + v0 + c_a) * D + r_a];
        st[j][1] = state[(size_t(h) * V_FULL + v0 + c_b) * D + r_a];
        st[j][2] = state[(size_t(h) * V_FULL + v0 + c_a) * D + r_b];
        st[j][3] = state[(size_t(h) * V_FULL + v0 + c_b) * D + r_b];
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int t0 = ch * C_TOK;
        const int valid_tok = min(C_TOK, rows - t0);
        const int valid_u = valid_tok * R;
        const size_t idx = size_t(h) * size_t(n_chunks) + size_t(ch);
        const uint16_t* const k_in = wy_k + idx * kWyKChunkElems;
        const uint8_t* const v_base = wy_v + idx * kWyVChunkBytes;
        const uint16_t* const q_in = reinterpret_cast<const uint16_t*>(v_base);
        const uint16_t* const p_in = reinterpret_cast<const uint16_t*>(v_base + 16 * 128 * 2);
        const uint16_t* const inv_in = reinterpret_cast<const uint16_t*>(v_base + 16 * 128 * 2 + 16 * 48 * 2);
        const float* const meta_in = reinterpret_cast<const float*>(v_base + 16 * 128 * 2 + 16 * 48 * 2 + 48 * 48 * 2);

        // 1. Load precomputed K[48,128], Q[16,128], P[16,48], inv[48,48], meta, and FP16 state into smem
        for (int i = tid; i < C * (D / 8); i += 256) {
            const int r = i >> 4, c8 = (i & 15) << 3;
            *reinterpret_cast<uint4*>(&s.k.data[r * F16Mat<48, 128>::STRIDE + c8]) =
                *reinterpret_cast<const uint4*>(&k_in[r * D + c8]);
        }
        for (int i = tid; i < C_TOK * (D / 8); i += 256) {
            const int r = i >> 4, c8 = (i & 15) << 3;
            *reinterpret_cast<uint4*>(&s.q.data[r * F16Mat<16, 128>::STRIDE + c8]) =
                *reinterpret_cast<const uint4*>(&q_in[r * D + c8]);
        }
        if (tid < 96) {   // 16 * (48 / 8) = 96 uint4s
            const int r = tid / 6, c8 = (tid % 6) * 8;
            *reinterpret_cast<uint4*>(&s.p.data[r * F16Mat<16, 48>::STRIDE + c8]) =
                *reinterpret_cast<const uint4*>(&p_in[r * C + c8]);
        }
        for (int i = tid; i < C * (C / 8); i += 256) {   // 48 * 6 = 288 uint4s
            const int r = i / 6, c8 = (i % 6) * 8;
            *reinterpret_cast<uint4*>(&s.inv.data[r * F16Mat<48, 48>::STRIDE + c8]) =
                *reinterpret_cast<const uint4*>(&inv_in[r * C + c8]);
        }
        if (tid < 16) s.exp_p_tok[tid] = meta_in[tid];
        if (tid < 48) {
            s.rel_dec_end[tid] = meta_in[16 + tid];
            s.beta[tid] = meta_in[64 + tid];
        }
        const float dec_end = meta_in[112];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ti = warp + j * WARPS;
            const int r0 = (ti >> 1) * 16, c0 = (ti & 1) * 8;
            s.scr.state.store2(r0 + gid, c0 + 2 * tid_g, make_float2(st[j][0], st[j][1]));
            s.scr.state.store2(r0 + gid + 8, c0 + 2 * tid_g, make_float2(st[j][2], st[j][3]));
        }
        __syncthreads();

        // 2. Warps 0..5: delta = beta * (V - exp_p * (K @ S)) (exact FP32 formula, zero exp_p FP16 underflow!)
        //    Warps 6..7: base_out = exp_p_tok * (Q @ S)
        if (warp < 6) {
            const int r0 = (warp >> 1) * 16, c0 = (warp & 1) * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            f16_mma<D, false, true>(acc, s.k, s.scr.state, r0, c0, lane);
            const int u_a = r0 + gid, u_b = u_a + 8;
            const int vc0 = c0 + 2 * tid_g, vc1 = vc0 + 1;
            float d00 = 0.f, d01 = 0.f, d10 = 0.f, d11 = 0.f;
            if (u_a < valid_u) {
                const int ta = u_a / R, ma = u_a - ta * R;
                const float* vp = mixed + size_t(t0 + ta) * tok_stride + v_off + size_t(ma * n_head + h) * V_FULL + v0;
                const float dec = s.exp_p_tok[ta], bv = s.beta[u_a];
                d00 = bv * (vp[vc0] - dec * acc[0]);
                d01 = bv * (vp[vc1] - dec * acc[1]);
            }
            if (u_b < valid_u) {
                const int tb = u_b / R, mb = u_b - tb * R;
                const float* vp = mixed + size_t(t0 + tb) * tok_stride + v_off + size_t(mb * n_head + h) * V_FULL + v0;
                const float dec = s.exp_p_tok[tb], bv = s.beta[u_b];
                d10 = bv * (vp[vc0] - dec * acc[2]);
                d11 = bv * (vp[vc1] - dec * acc[3]);
            }
            s.delta.store2(u_a, vc0, make_float2(d00, d01));
            s.delta.store2(u_b, vc0, make_float2(d10, d11));
        } else {
            const int c0 = (warp - 6) * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            f16_mma<D, false, true>(acc, s.q, s.scr.state, 0, c0, lane);
            const int ta = gid, tb = gid + 8, vc0 = c0 + 2 * tid_g;
            const float da = s.exp_p_tok[ta], db = s.exp_p_tok[tb];
            s.base_out[ta * V + vc0]     = da * acc[0];
            s.base_out[ta * V + vc0 + 1] = da * acc[1];
            s.base_out[tb * V + vc0]     = db * acc[2];
            s.base_out[tb * V + vc0 + 1] = db * acc[3];
        }
        __syncthreads();

        // 3. solved = inv @ delta (6 tiles of 16x8) -> s.scr.solved (reusing dead s.scr.state)
        if (warp < 6) {
            const int r0 = (warp >> 1) * 16, c0 = (warp & 1) * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            f16_mma<C, false, true>(acc, s.inv, s.delta, r0, c0, lane);
            s.scr.solved.store2(r0 + gid, c0 + 2 * tid_g, make_float2(acc[0], acc[1]));
            s.scr.solved.store2(r0 + gid + 8, c0 + 2 * tid_g, make_float2(acc[2], acc[3]));
        }
        __syncthreads();

        // 4. Warps 0..1: Output = (base_out + P @ solved) * Q_SCALE; Warps 2..7: build s.delta for state update
        if (warp < 2) {
            const int c0 = warp * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            f16_mma<C, false, true>(acc, s.p, s.scr.solved, 0, c0, lane);
            const int ta = gid, tb = gid + 8, vc0 = c0 + 2 * tid_g;
            if (ta < valid_tok) {
                float* dst = raw_out + (size_t(t0 + ta) * n_head + h) * V_FULL + v0;
                dst[vc0]     = (s.base_out[ta * V + vc0] + acc[0]) * Q_SCALE;
                dst[vc0 + 1] = (s.base_out[ta * V + vc0 + 1] + acc[1]) * Q_SCALE;
            }
            if (tb < valid_tok) {
                float* dst = raw_out + (size_t(t0 + tb) * n_head + h) * V_FULL + v0;
                dst[vc0]     = (s.base_out[tb * V + vc0] + acc[2]) * Q_SCALE;
                dst[vc0 + 1] = (s.base_out[tb * V + vc0 + 1] + acc[3]) * Q_SCALE;
            }
        } else {
            const int wtid = (warp - 2) * 32 + lane;   // 192 threads
            for (int i = wtid; i < C * (V / 2); i += 192) {
                const int r = i >> 3, c2 = (i & 7) << 1;
                const float sc = s.rel_dec_end[r];
                const float2 sv = __half22float2(*reinterpret_cast<const __half2*>(&s.scr.solved.data[r * F16Mat<48, 16>::STRIDE + c2]));
                s.delta.store2(r, c2, make_float2(sv.x * sc, sv.y * sc));
            }
        }
        __syncthreads();

        // 5. State update: S = dec_end * S + K_norm^T @ delta (16 tiles, 2/warp; s.k stays resident in smem!)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ti = warp + j * WARPS;
            const int r0 = (ti >> 1) * 16, c0 = (ti & 1) * 8;
            st[j][0] *= dec_end; st[j][1] *= dec_end;
            st[j][2] *= dec_end; st[j][3] *= dec_end;
            f16_mma<C, true, true>(st[j], s.k, s.delta, r0, c0, lane);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ti = warp + j * WARPS;
        const int r0 = (ti >> 1) * 16, c0 = (ti & 1) * 8;
        const int r_a = r0 + gid, r_b = r_a + 8;
        const int c_a = c0 + 2 * tid_g, c_b = c_a + 1;
        state[(size_t(h) * V_FULL + v0 + c_a) * D + r_a] = st[j][0];
        state[(size_t(h) * V_FULL + v0 + c_b) * D + r_a] = st[j][1];
        state[(size_t(h) * V_FULL + v0 + c_a) * D + r_b] = st[j][2];
        state[(size_t(h) * V_FULL + v0 + c_b) * D + r_b] = st[j][3];
    }
#else
    (void) mixed; (void) wy_k; (void) wy_v; (void) state; (void) raw_out;
    (void) n_head; (void) rows; (void) n_chunks;
#endif
}

// ---- 4. Lightning Indexer 4-head scoring (dim = 128) ----

// 8 warps = 256 threads per block; each block scores 32 keys for up to 4 tokens (or 1 token when rows < 4).
// Every warp processes 1 key at a time across all 32 lanes (each lane handles 4 dims of dim=128 via uint2 fp16 load).
__global__ void idx_score_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                 const uint16_t* __restrict__ k_cache, float* __restrict__ score,
                                 int score_stride, int n_head, long long pos, int rows, float scale,
                                 const long long* __restrict__ at) {
    constexpr int DIM = 128;
    constexpr int KEYS_PER_BLK = 32;
    constexpr int MAX_TOK_BLK = 4;
    constexpr int MAX_H = 8;

    __shared__ float sq[MAX_TOK_BLK][MAX_H][DIM];
    __shared__ float sw[MAX_TOK_BLK][MAX_H];
    __shared__ long long svis[MAX_TOK_BLK];

    const int t0 = blockIdx.y * MAX_TOK_BLK;
    const int nt = min(MAX_TOK_BLK, rows - t0);
    const long long k0 = (long long) blockIdx.x * KEYS_PER_BLK;

    if (threadIdx.x < nt) {
        svis[threadIdx.x] = position(at, pos, t0 + threadIdx.x) + 1;
    }
    __syncthreads();
    long long max_vis = 0;
    for (int tt = 0; tt < nt; ++tt) max_vis = max(max_vis, svis[tt]);
    if (k0 >= max_vis) return;

    const int q_elems = nt * n_head * DIM;
    for (int i = threadIdx.x; i < q_elems; i += blockDim.x) {
        const int tt = i / (n_head * DIM);
        const int rem = i - tt * n_head * DIM;
        const int hh = rem / DIM;
        const int dd = rem - hh * DIM;
        sq[tt][hh][dd] = q[(size_t(t0 + tt) * n_head + hh) * DIM + dd];
    }
    for (int i = threadIdx.x; i < nt * n_head; i += blockDim.x) {
        const int tt = i / n_head, hh = i % n_head;
        sw[tt][hh] = w[size_t(t0 + tt) * n_head + hh] * scale;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    const int nk = (int) min((long long) KEYS_PER_BLK, max_vis - k0);

    for (int kk = wid; kk < nk; kk += warps) {
        const long long kp = k0 + kk;
        const uint2 raw = ((const uint2*) (k_cache + size_t(kp) * DIM))[lane];
        const float2 a = __half22float2(*(const __half2*) &raw.x);
        const float2 b = __half22float2(*(const __half2*) &raw.y);
        for (int tt = 0; tt < nt; ++tt) {
            if (kp >= svis[tt]) continue;
            float acc = 0.0f;
            for (int hh = 0; hh < n_head; ++hh) {
                const float4 qv = ((const float4*) sq[tt][hh])[lane];
                float dot = qv.x * a.x + qv.y * a.y + qv.z * b.x + qv.w * b.y;
                dot = warp_sum(dot);
                if (lane == 0) acc += fmaxf(dot, 0.0f) * sw[tt][hh];
            }
            if (lane == 0) score[size_t(t0 + tt) * score_stride + kp] = acc;
        }
    }
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half_as_ushort(__float2half(src[i]));
}

// work layout from cuBLAS: [c * n_head, n_keys] row-major (column-major [n_keys, c * n_head])
__global__ void idx_weigh_batch_kernel(const float* __restrict__ work, const float* __restrict__ w,
                                       float* __restrict__ score, int score_stride,
                                       int n_keys, int n_head, long long pos, float scale) {
    const int kp = blockIdx.x * blockDim.x + threadIdx.x;
    if (kp >= n_keys) return;
    const int tt = blockIdx.y;
    if ((long long) kp > pos + tt) return;
    const float* wt = w + size_t(tt) * n_head;
    const float* row_base = work + size_t(tt) * n_head * n_keys + kp;
    float acc = 0.0f;
    for (int hh = 0; hh < n_head; ++hh) {
        const float d = row_base[size_t(hh) * n_keys];
        acc += fmaxf(d, 0.0f) * wt[hh];
    }
    score[size_t(tt) * score_stride + kp] = acc * scale;
}

// ---- 5. MQA Sparse/Dense Attention (kv_heads = 1, dim = 256) ----

// Load 8 values starting at element 8*c of row `r` from fp16 / q8_0 / q4_0 cache into uint4 (8 halfs).
__device__ __forceinline__ uint4 load_kv_8(const uint16_t* f16, Kvq8 q, int r, int c, int dim) {
    if (!q.codes) {
        return ((const uint4*) (f16 + size_t(r) * dim))[c];
    }
    const int elem0 = 8 * c;
    const int blk = elem0 >> 5;
    const int off = elem0 & 31;
    const uint16_t sc_raw = __ldg(q.scales + size_t(r) * (dim >> 5) + blk);
    if (!q.q4) {
        const uint2 raw = reinterpret_cast<const uint2*>(q.codes + size_t(r) * dim)[c];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
        // Vectorized 64-bit load of 8 int8 codes + fast bit-exact IEEE-754 FP16 PRMT+HADD2+HMUL2 dequant:
        // (int8 ^ 0x80) | 0x6400 == half(1152 + int8); subtract 1152.0f -> exact half(int8); multiply by half(sc)!
        const __half2 sc2 = __half2half2(__ushort_as_half(sc_raw));
        const __half2 bias2 = __float2half2_rn(1152.0f);
        const uint32_t u0 = raw.x ^ 0x80808080u;
        const uint32_t u1 = raw.y ^ 0x80808080u;
        constexpr uint32_t kExp = 0x64646464u;
        const uint32_t p0 = __byte_perm(u0, kExp, 0x5140);
        const uint32_t p1 = __byte_perm(u0, kExp, 0x7362);
        const uint32_t p2 = __byte_perm(u1, kExp, 0x5140);
        const uint32_t p3 = __byte_perm(u1, kExp, 0x7362);
        uint4 out;
        *reinterpret_cast<__half2*>(&out.x) = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p0), bias2), sc2);
        *reinterpret_cast<__half2*>(&out.y) = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p1), bias2), sc2);
        *reinterpret_cast<__half2*>(&out.z) = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p2), bias2), sc2);
        *reinterpret_cast<__half2*>(&out.w) = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&p3), bias2), sc2);
        return out;
#else
        const float sc = __half2float(__ushort_as_half(sc_raw));
        const uint32_t w0 = raw.x, w1 = raw.y;
        uint4 out;
        *reinterpret_cast<__half2*>(&out.x) = __floats2half2_rn(float(int8_t(w0 & 0xff)) * sc, float(int8_t((w0 >> 8) & 0xff)) * sc);
        *reinterpret_cast<__half2*>(&out.y) = __floats2half2_rn(float(int8_t((w0 >> 16) & 0xff)) * sc, float(int8_t((w0 >> 24) & 0xff)) * sc);
        *reinterpret_cast<__half2*>(&out.z) = __floats2half2_rn(float(int8_t(w1 & 0xff)) * sc, float(int8_t((w1 >> 8) & 0xff)) * sc);
        *reinterpret_cast<__half2*>(&out.w) = __floats2half2_rn(float(int8_t((w1 >> 16) & 0xff)) * sc, float(int8_t((w1 >> 24) & 0xff)) * sc);
        return out;
#endif
    }
    const float sc = __half2float(__ushort_as_half(sc_raw));
    float vals[8];
    {
        // store_q4 layout: low nibble of byte j (0..15) is element j, high nibble of byte j is element j+16
        const uint8_t* cr = (const uint8_t*) q.codes + size_t(r) * (dim >> 1) + blk * 16;
        const int b0 = off < 16 ? off : off - 16;
        const uint2 raw = *reinterpret_cast<const uint2*>(cr + b0);
        const uint32_t w0 = raw.x, w1 = raw.y;
        if (off < 16) {
            vals[0] = float(int(w0 & 0x0f) - 8) * sc;
            vals[1] = float(int((w0 >> 8) & 0x0f) - 8) * sc;
            vals[2] = float(int((w0 >> 16) & 0x0f) - 8) * sc;
            vals[3] = float(int((w0 >> 24) & 0x0f) - 8) * sc;
            vals[4] = float(int(w1 & 0x0f) - 8) * sc;
            vals[5] = float(int((w1 >> 8) & 0x0f) - 8) * sc;
            vals[6] = float(int((w1 >> 16) & 0x0f) - 8) * sc;
            vals[7] = float(int((w1 >> 24) & 0x0f) - 8) * sc;
        } else {
            vals[0] = float(int((w0 >> 4) & 0x0f) - 8) * sc;
            vals[1] = float(int((w0 >> 12) & 0x0f) - 8) * sc;
            vals[2] = float(int((w0 >> 20) & 0x0f) - 8) * sc;
            vals[3] = float(int((w0 >> 28) & 0x0f) - 8) * sc;
            vals[4] = float(int((w1 >> 4) & 0x0f) - 8) * sc;
            vals[5] = float(int((w1 >> 12) & 0x0f) - 8) * sc;
            vals[6] = float(int((w1 >> 20) & 0x0f) - 8) * sc;
            vals[7] = float(int((w1 >> 28) & 0x0f) - 8) * sc;
        }
    }
    uint4 out;
    *(half2*) &out.x = __floats2half2_rn(vals[0], vals[1]);
    *(half2*) &out.y = __floats2half2_rn(vals[2], vals[3]);
    *(half2*) &out.z = __floats2half2_rn(vals[4], vals[5]);
    *(half2*) &out.w = __floats2half2_rn(vals[6], vals[7]);
    return out;
}

// 8 warps = 256 threads per block; each block computes 16 query heads (2 heads/warp) of one token, sharing K & V tiles
// of 32 keys -> loads and dequantizes K & V ONCE for all 16 MQA heads (2x less HBM bandwidth & gather work in prefill!).
__global__ void mqa_attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_f16,
                                  const uint16_t* __restrict__ v_f16, Kvq8 kq8, Kvq8 vq8,
                                  const int32_t* __restrict__ sel, int sel_stride, int n_top,
                                  float* __restrict__ out, int n_head, float scale,
                                  long long pos, const long long* __restrict__ at) {
    constexpr int DIM = 256;
    constexpr int WARPS = 8;
    constexpr int GROUP_HEADS = 16;   // 2 heads per warp
    constexpr int TILE_K = 32;
    constexpr int PITCH = DIM / 2;    // 128 uint32 words = 256 halves

    __shared__ uint32_t sk[TILE_K][PITCH];
    __shared__ uint32_t sv[TILE_K][PITCH];
    __shared__ float sp[GROUP_HEADS][TILE_K];
    __shared__ int srow[TILE_K];

    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int h0 = blockIdx.x * GROUP_HEADS + w;
    const int h1 = h0 + WARPS;
    const int t = blockIdx.y;

    const long long p = position(at, pos, t);
    const int n_key = sel ? (int) min(p + 1, (long long) n_top) : (int) (p + 1);

    float q0[8] = {}, q1[8] = {};
    if (h0 < n_head) {
        const float4* qh = (const float4*) (q + (size_t(t) * n_head + h0) * DIM);
        const float4 qa = qh[2 * lane], qb = qh[2 * lane + 1];
        q0[0] = qa.x; q0[1] = qa.y; q0[2] = qa.z; q0[3] = qa.w;
        q0[4] = qb.x; q0[5] = qb.y; q0[6] = qb.z; q0[7] = qb.w;
    }
    if (h1 < n_head) {
        const float4* qh = (const float4*) (q + (size_t(t) * n_head + h1) * DIM);
        const float4 qa = qh[2 * lane], qb = qh[2 * lane + 1];
        q1[0] = qa.x; q1[1] = qa.y; q1[2] = qa.z; q1[3] = qa.w;
        q1[4] = qb.x; q1[5] = qb.y; q1[6] = qb.z; q1[7] = qb.w;
    }

    float o0[8] = {}, o1[8] = {};
    float m0 = neg_inf(), l0 = 0.0f;
    float m1 = neg_inf(), l1 = 0.0f;

    for (int k0 = 0; k0 < n_key; k0 += TILE_K) {
        const int nk = min(TILE_K, n_key - k0);
        if (threadIdx.x < TILE_K) {
            const int k = k0 + threadIdx.x;
            srow[threadIdx.x] = (threadIdx.x < nk) ? (sel ? sel[size_t(t) * sel_stride + k] : k) : 0;
        }
        __syncthreads();

        for (int i = threadIdx.x; i < TILE_K * (DIM / 8); i += blockDim.x) {
            const int kk = i >> 5;
            const int c = i & 31;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kk < nk) {
                const int r = srow[kk];
                kv = load_kv_8(k_f16, kq8, r, c, DIM);
                vv = load_kv_8(v_f16, vq8, r, c, DIM);
            }
            ((uint4*) sk[kk])[c] = kv;
            ((uint4*) sv[kk])[c] = vv;
        }
        __syncthreads();

        float s_lane0 = neg_inf(), s_lane1 = neg_inf();
        for (int kk = 0; kk < nk; ++kk) {
            const uint4 kv = ((const uint4*) sk[kk])[lane];
            const float2 a = __half22float2(*(const __half2*) &kv.x);
            const float2 b = __half22float2(*(const __half2*) &kv.y);
            const float2 c = __half22float2(*(const __half2*) &kv.z);
            const float2 d = __half22float2(*(const __half2*) &kv.w);
            float d0 = q0[0] * a.x + q0[1] * a.y + q0[2] * b.x + q0[3] * b.y +
                       q0[4] * c.x + q0[5] * c.y + q0[6] * d.x + q0[7] * d.y;
            float d1 = q1[0] * a.x + q1[1] * a.y + q1[2] * b.x + q1[3] * b.y +
                       q1[4] * c.x + q1[5] * c.y + q1[6] * d.x + q1[7] * d.y;
            d0 = warp_sum(d0) * scale;
            d1 = warp_sum(d1) * scale;
            if (lane == kk) {
                s_lane0 = d0;
                s_lane1 = d1;
            }
        }

        {
            const float mn = fmaxf(m0, warp_max(s_lane0));
            const float alpha = (m0 == neg_inf()) ? 0.0f : expf(m0 - mn);
            const float e = (lane < nk) ? expf(s_lane0 - mn) : 0.0f;
            l0 = l0 * alpha + warp_sum(e);
            m0 = mn;
            sp[w][lane] = e;
#pragma unroll
            for (int j = 0; j < 8; ++j) o0[j] *= alpha;
        }
        {
            const float mn = fmaxf(m1, warp_max(s_lane1));
            const float alpha = (m1 == neg_inf()) ? 0.0f : expf(m1 - mn);
            const float e = (lane < nk) ? expf(s_lane1 - mn) : 0.0f;
            l1 = l1 * alpha + warp_sum(e);
            m1 = mn;
            sp[w + WARPS][lane] = e;
#pragma unroll
            for (int j = 0; j < 8; ++j) o1[j] *= alpha;
        }
        __syncwarp();

        for (int kk = 0; kk < nk; ++kk) {
            const float p0 = sp[w][kk];
            const float p1 = sp[w + WARPS][kk];
            const uint4 vv = ((const uint4*) sv[kk])[lane];
            const float2 a = __half22float2(*(const __half2*) &vv.x);
            const float2 b = __half22float2(*(const __half2*) &vv.y);
            const float2 c = __half22float2(*(const __half2*) &vv.z);
            const float2 d = __half22float2(*(const __half2*) &vv.w);
            o0[0] += p0 * a.x; o0[1] += p0 * a.y; o0[2] += p0 * b.x; o0[3] += p0 * b.y;
            o0[4] += p0 * c.x; o0[5] += p0 * c.y; o0[6] += p0 * d.x; o0[7] += p0 * d.y;
            o1[0] += p1 * a.x; o1[1] += p1 * a.y; o1[2] += p1 * b.x; o1[3] += p1 * b.y;
            o1[4] += p1 * c.x; o1[5] += p1 * c.y; o1[6] += p1 * d.x; o1[7] += p1 * d.y;
        }
        __syncthreads();
    }

    if (h0 < n_head) {
        const float inv = l0 > 0.0f ? 1.0f / l0 : 0.0f;
        float4* oh = (float4*) (out + (size_t(t) * n_head + h0) * DIM);
        oh[2 * lane]     = make_float4(o0[0] * inv, o0[1] * inv, o0[2] * inv, o0[3] * inv);
        oh[2 * lane + 1] = make_float4(o0[4] * inv, o0[5] * inv, o0[6] * inv, o0[7] * inv);
    }
    if (h1 < n_head) {
        const float inv = l1 > 0.0f ? 1.0f / l1 : 0.0f;
        float4* oh = (float4*) (out + (size_t(t) * n_head + h1) * DIM);
        oh[2 * lane]     = make_float4(o1[0] * inv, o1[1] * inv, o1[2] * inv, o1[3] * inv);
        oh[2 * lane + 1] = make_float4(o1[4] * inv, o1[5] * inv, o1[6] * inv, o1[7] * inv);
    }
}

// Ampere+ (sm_80) FP16 Tensor Core MQA prefill kernel (n_head = 16, DIM = 256, TILE_K = 32, 8 warps = 256 threads).
// 8 warps double K/V dequant bandwidth (4 iters/thread instead of 8) and halve per-warp P@V accumulator registers (4 tiles/warp).
__global__ void __launch_bounds__(256, 2)
mqa_attend_mma_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_f16,
                      const uint16_t* __restrict__ v_f16, Kvq8 kq8, Kvq8 vq8,
                      const int32_t* __restrict__ sel, int sel_stride, int n_top,
                      float* __restrict__ out, float scale,
                      long long pos, const long long* __restrict__ at) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int DIM = 256;
    constexpr int H = 16;
    constexpr int TILE_K = 32;
    constexpr int QKV_ST = DIM + 8;   // 264 halves = +16B padding -> bank-conflict-free
    constexpr int P_ST = TILE_K + 8;  // 40 halves

    __shared__ uint16_t sq[H][QKV_ST];
    __shared__ uint16_t sk[TILE_K][QKV_ST];
    __shared__ uint16_t sv[TILE_K][QKV_ST];
    __shared__ uint16_t sp[H][P_ST];
    __shared__ float s_scores[H][TILE_K];
    __shared__ float s_alpha[H];
    __shared__ float s_inv_l[H];
    __shared__ int srow[TILE_K];

    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;   // 0..7
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int t = blockIdx.y;

    const long long p = position(at, pos, t);
    const int n_key = sel ? (int) min(p + 1, (long long) n_top) : (int) (p + 1);

    // Load Q[16, 256] once as FP16 into shared memory (256 threads, 4 float4s/thread)
    const float4* qt4 = reinterpret_cast<const float4*>(q + size_t(t) * H * DIM);
    for (int i = threadIdx.x; i < H * (DIM / 4); i += 256) {
        const int h = i >> 6;
        const int c4 = (i & 63) << 2;
        const float4 v = qt4[i];
        const __half2 h01 = __floats2half2_rn(v.x, v.y);
        const __half2 h23 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint32_t*>(&sq[h][c4])     = *reinterpret_cast<const uint32_t*>(&h01);
        *reinterpret_cast<uint32_t*>(&sq[h][c4 + 2]) = *reinterpret_cast<const uint32_t*>(&h23);
    }

    // Per-warp online softmax state for 2 heads owned by warp w: heads [w*2, w*2+1]
    float mh[2] = {neg_inf(), neg_inf()};
    float lh[2] = {0.f, 0.f};

    // Output O[16, 256] = 32 tiles of 16x8 -> 4 tiles per warp (cols [w*32 .. w*32+31])!
    float acc_o[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc_o[j][0] = acc_o[j][1] = acc_o[j][2] = acc_o[j][3] = 0.f;

    __syncthreads();

    for (int k0 = 0; k0 < n_key; k0 += TILE_K) {
        const int nk = min(TILE_K, n_key - k0);
        if (threadIdx.x < TILE_K) {
            const int k = k0 + threadIdx.x;
            srow[threadIdx.x] = (threadIdx.x < nk) ? (sel ? sel[size_t(t) * sel_stride + k] : k) : 0;
        }
        __syncthreads();

        // Cooperative load + dequant of 32 K and V rows into sk/sv (1024 uint4s / 256 threads = 4 iters!)
        for (int i = threadIdx.x; i < TILE_K * (DIM / 8); i += 256) {
            const int kk = i >> 5;
            const int c = i & 31;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kk < nk) {
                const int r = srow[kk];
                kv = load_kv_8(k_f16, kq8, r, c, DIM);
                vv = load_kv_8(v_f16, vq8, r, c, DIM);
            }
            *reinterpret_cast<uint4*>(&sk[kk][c * 8]) = kv;
            *reinterpret_cast<uint4*>(&sv[kk][c * 8]) = vv;
        }
        __syncthreads();

        // 1. Q[16, 256] @ K[32, 256]^T -> warps 0..3 compute keys [w*8 .. w*8+7] over dk=0..127,
        //    warps 4..7 compute keys [(w-4)*8 .. +7] over dk=128..255! (All 8 warps active!)
        const int kw = w & 3;
        const int khalf = w >> 2;         // 0: dk=[0..127], 1: dk=[128..255]
        float s_tile[4] = {0.f, 0.f, 0.f, 0.f};
        const int k_base = kw * 8;
        const int k_col = k_base + gid;
        const int dk_beg = khalf * 128;
#pragma unroll
        for (int dk = dk_beg; dk < dk_beg + 128; dk += 16) {
            uint32_t qa[4], kb[2];
            const int c_a = dk + 2 * tid_g, c_b = c_a + 8;
            qa[0] = *reinterpret_cast<const uint32_t*>(&sq[gid][c_a]);
            qa[1] = *reinterpret_cast<const uint32_t*>(&sq[gid + 8][c_a]);
            qa[2] = *reinterpret_cast<const uint32_t*>(&sq[gid][c_b]);
            qa[3] = *reinterpret_cast<const uint32_t*>(&sq[gid + 8][c_b]);
            kb[0] = *reinterpret_cast<const uint32_t*>(&sk[k_col][c_a]);
            kb[1] = *reinterpret_cast<const uint32_t*>(&sk[k_col][c_b]);
            mma_m16n8k16_f16(s_tile, qa, kb);
        }
        if (khalf == 0) {
            s_scores[gid][k_base + 2 * tid_g]         = s_tile[0] * scale;
            s_scores[gid][k_base + 2 * tid_g + 1]     = s_tile[1] * scale;
            s_scores[gid + 8][k_base + 2 * tid_g]     = s_tile[2] * scale;
            s_scores[gid + 8][k_base + 2 * tid_g + 1] = s_tile[3] * scale;
        }
        __syncthreads();
        if (khalf == 1) {
            s_scores[gid][k_base + 2 * tid_g]         += s_tile[0] * scale;
            s_scores[gid][k_base + 2 * tid_g + 1]     += s_tile[1] * scale;
            s_scores[gid + 8][k_base + 2 * tid_g]     += s_tile[2] * scale;
            s_scores[gid + 8][k_base + 2 * tid_g + 1] += s_tile[3] * scale;
        }
        __syncthreads();

        // 2. Online softmax: each of 8 warps updates 2 heads across all 32 keys
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int h = w * 2 + hi;
            const float sc = (lane < nk) ? s_scores[h][lane] : neg_inf();
            const float mx = warp_max(sc);
            const float mn = fmaxf(mh[hi], mx);
            const float alpha = (mh[hi] == neg_inf()) ? 0.f : expf(mh[hi] - mn);
            const float e = (lane < nk) ? expf(sc - mn) : 0.f;
            lh[hi] = lh[hi] * alpha + warp_sum(e);
            mh[hi] = mn;
            const __half eh = __float2half_rn(e);
            sp[h][lane] = *reinterpret_cast<const uint16_t*>(&eh);
            if (lane == 0) s_alpha[h] = alpha;
        }
        __syncthreads();

        // 3. Rescale O and accumulate P[16, 32] @ V[32, 256] (4 tiles/warp, 2 k16 steps each)
        const float a_lo = s_alpha[gid];
        const float a_hi = s_alpha[gid + 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_o[j][0] *= a_lo; acc_o[j][1] *= a_lo;
            acc_o[j][2] *= a_hi; acc_o[j][3] *= a_hi;
        }
#pragma unroll
        for (int kk = 0; kk < TILE_K; kk += 16) {
            uint32_t pa[4];
            const int c_a = kk + 2 * tid_g, c_b = c_a + 8;
            pa[0] = *reinterpret_cast<const uint32_t*>(&sp[gid][c_a]);
            pa[1] = *reinterpret_cast<const uint32_t*>(&sp[gid + 8][c_a]);
            pa[2] = *reinterpret_cast<const uint32_t*>(&sp[gid][c_b]);
            pa[3] = *reinterpret_cast<const uint32_t*>(&sp[gid + 8][c_b]);
            const int row_a = kk + 2 * tid_g, row_b = row_a + 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int dcol = w * 32 + j * 8 + gid;
                uint32_t vb[2];
                vb[0] = uint32_t(sv[row_a][dcol]) | (uint32_t(sv[row_a + 1][dcol]) << 16);
                vb[1] = uint32_t(sv[row_b][dcol]) | (uint32_t(sv[row_b + 1][dcol]) << 16);
                mma_m16n8k16_f16(acc_o[j], pa, vb);
            }
        }
        __syncthreads();
    }

    if (lane == 0) {
        s_inv_l[w * 2 + 0] = (lh[0] > 0.f) ? (1.0f / lh[0]) : 0.f;
        s_inv_l[w * 2 + 1] = (lh[1] > 0.f) ? (1.0f / lh[1]) : 0.f;
    }
    __syncthreads();

    const float inv_lo = s_inv_l[gid];
    const float inv_hi = s_inv_l[gid + 8];
    float* out_lo = out + (size_t(t) * H + gid) * DIM + w * 32;
    float* out_hi = out + (size_t(t) * H + gid + 8) * DIM + w * 32;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c = j * 8 + 2 * tid_g;
        out_lo[c]     = acc_o[j][0] * inv_lo;
        out_lo[c + 1] = acc_o[j][1] * inv_lo;
        out_hi[c]     = acc_o[j][2] * inv_hi;
        out_hi[c + 1] = acc_o[j][3] * inv_hi;
    }
#else
    (void) q; (void) k_f16; (void) v_f16; (void) kq8; (void) vq8;
    (void) sel; (void) sel_stride; (void) n_top; (void) out; (void) scale; (void) pos; (void) at;
#endif
}

bool sm80_kernel_ok(const void* fn) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
    (void) fn;
    return false;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 8)
        return false;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.binaryVersion >= 80 || attr.ptxVersion >= 80;
#endif
}

bool use_gdp_mma() {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_NC_GDP_MMA");
        return !v || v[0] != '0';
    }();
    if (!env_on) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32)
        return sm80_kernel_ok((const void*) gdp_chunk_mma_kernel);
    static int cache[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int& v = cache[dev];
    if (v < 0) v = sm80_kernel_ok((const void*) gdp_chunk_mma_kernel) ? 1 : 0;
    return v != 0;
}

bool use_mqa_mma() {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_NC_MQA_MMA");
        return !v || v[0] != '0';
    }();
    if (!env_on) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32)
        return sm80_kernel_ok((const void*) mqa_attend_mma_kernel);
    static int cache[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int& v = cache[dev];
    if (v < 0) v = sm80_kernel_ok((const void*) mqa_attend_mma_kernel) ? 1 : 0;
    return v != 0;
}

// In-CTA 8-warp Split-K MQA decode kernel: 1 CTA per (head, token) -> 16*rows CTAs (8x more SMs active at rows=1..8!),
// ZERO __syncthreads() inside the key loop (each warp streams K/V straight into registers), single online-softmax merge at end.
__global__ void mqa_attend_splitk_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_f16,
                                         const uint16_t* __restrict__ v_f16, Kvq8 kq8, Kvq8 vq8,
                                         const int32_t* __restrict__ sel, int sel_stride, int n_top,
                                         float* __restrict__ out, int n_head, float scale,
                                         long long pos, const long long* __restrict__ at) {
    constexpr int DIM = 256;
    constexpr int NWARPS = 8;

    __shared__ float sm[NWARPS];
    __shared__ float sl[NWARPS];
    __shared__ float so[NWARPS][DIM];

    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    const int h = blockIdx.x;
    const int t = blockIdx.y;

    const long long p = position(at, pos, t);
    const int n_key = sel ? (int) min(p + 1, (long long) n_top) : (int) (p + 1);

    const float4* qh = (const float4*) (q + (size_t(t) * n_head + h) * DIM);
    const float4 qa = qh[2 * lane], qb = qh[2 * lane + 1];
    const float q0 = qa.x, q1 = qa.y, q2 = qa.z, q3 = qa.w;
    const float q4 = qb.x, q5 = qb.y, q6 = qb.z, q7 = qb.w;

    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f, o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f;
    float m = neg_inf();
    float l = 0.0f;

    const int32_t* sel_t = sel ? (sel + size_t(t) * sel_stride) : nullptr;
    for (int k = w; k < n_key; k += NWARPS) {
        const int r = sel_t ? sel_t[k] : k;
        const uint4 kv = load_kv_8(k_f16, kq8, r, lane, DIM);
        const float2 ka = __half22float2(*(const __half2*) &kv.x);
        const float2 kb = __half22float2(*(const __half2*) &kv.y);
        const float2 kc = __half22float2(*(const __half2*) &kv.z);
        const float2 kd = __half22float2(*(const __half2*) &kv.w);
        float dot = q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y +
                    q4 * kc.x + q5 * kc.y + q6 * kd.x + q7 * kd.y;
        dot = warp_sum(dot) * scale;

        const float mn = fmaxf(m, dot);
        const float alpha = (m == neg_inf()) ? 0.0f : expf(m - mn);
        const float e = expf(dot - mn);
        l = l * alpha + e;
        m = mn;

        const uint4 vv = load_kv_8(v_f16, vq8, r, lane, DIM);
        const float2 va = __half22float2(*(const __half2*) &vv.x);
        const float2 vb = __half22float2(*(const __half2*) &vv.y);
        const float2 vc = __half22float2(*(const __half2*) &vv.z);
        const float2 vd = __half22float2(*(const __half2*) &vv.w);
        o0 = o0 * alpha + e * va.x; o1 = o1 * alpha + e * va.y;
        o2 = o2 * alpha + e * vb.x; o3 = o3 * alpha + e * vb.y;
        o4 = o4 * alpha + e * vc.x; o5 = o5 * alpha + e * vc.y;
        o6 = o6 * alpha + e * vd.x; o7 = o7 * alpha + e * vd.y;
    }

    if (lane == 0) {
        sm[w] = m;
        sl[w] = l;
    }
    ((float4*) so[w])[2 * lane]     = make_float4(o0, o1, o2, o3);
    ((float4*) so[w])[2 * lane + 1] = make_float4(o4, o5, o6, o7);
    __syncthreads();

    if (w == 0) {
        float mg = neg_inf();
#pragma unroll
        for (int j = 0; j < NWARPS; ++j) mg = fmaxf(mg, sm[j]);
        float lg = 0.0f;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
#pragma unroll
        for (int j = 0; j < NWARPS; ++j) {
            const float mj = sm[j];
            if (mj == neg_inf()) continue;
            const float fj = expf(mj - mg);
            lg += sl[j] * fj;
            const float4 va = ((const float4*) so[j])[2 * lane];
            const float4 vb = ((const float4*) so[j])[2 * lane + 1];
            a0 += va.x * fj; a1 += va.y * fj; a2 += va.z * fj; a3 += va.w * fj;
            a4 += vb.x * fj; a5 += vb.y * fj; a6 += vb.z * fj; a7 += vb.w * fj;
        }
        const float inv = lg > 0.0f ? 1.0f / lg : 0.0f;
        float4* oh = (float4*) (out + (size_t(t) * n_head + h) * DIM);
        oh[2 * lane]     = make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
        oh[2 * lane + 1] = make_float4(a4 * inv, a5 * inv, a6 * inv, a7 * inv);
    }
}

}  // namespace

void hc_read_norm3(const float* streams, const float* w_read, const float* norm_w, float* out,
                   int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) != 0) throw std::invalid_argument("hc_read_norm3: n_embd must be a multiple of 4");
    hc_read_norm3_kernel<<<rows, 256, 0, cs(stream)>>>(streams, w_read, norm_w, out, n_embd, eps);
    ck("hc_read_norm3");
}

void hc_read_dual3(const float* streams,
                   const float* w_a, const float* norm_a, float* out_a,
                   const float* w_b, const float* norm_b, float* out_b,
                   int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) != 0) throw std::invalid_argument("hc_read_dual3: n_embd must be a multiple of 4");
    hc_read_dual3_kernel<<<rows, 256, 0, cs(stream)>>>(streams, w_a, norm_a, out_a, w_b, norm_b, out_b, n_embd, eps);
    ck("hc_read_dual3");
}

void hc_write3(float* streams, const float* w_mix, const float* w_write, const float* update,
               int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) != 0) throw std::invalid_argument("hc_write3: n_embd must be a multiple of 4");
    const int n4 = n_embd >> 2;
    hc_write3_kernel<<<dim3(grid(n4, 256), rows), 256, 0, cs(stream)>>>(streams, w_mix, w_write, update, nullptr, n_embd);
    ck("hc_write3");
}

void hc_write3_add(float* streams, const float* w_mix, const float* w_write,
                   const float* a, const float* b, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) != 0) throw std::invalid_argument("hc_write3_add: n_embd must be a multiple of 4");
    const int n4 = n_embd >> 2;
    hc_write3_kernel<<<dim3(grid(n4, 256), rows), 256, 0, cs(stream)>>>(streams, w_mix, w_write, a, b, n_embd);
    ck("hc_write3_add");
}

void hc_add_write3(float* streams, const float* w_write, const float* update,
                   int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    if ((n_embd & 3) != 0) throw std::invalid_argument("hc_add_write3: n_embd must be a multiple of 4");
    const int n4 = n_embd >> 2;
    hc_add_write3_kernel<<<dim3(grid(n4, 256), rows), 256, 0, cs(stream)>>>(streams, w_write, update, n_embd);
    ck("hc_add_write3");
}

void gdp_conv4_silu(const float* q, const float* k, const float* v,
                    int d_q, int d_k, int d_v,
                    float* state, const float* w, float* out, int rows, void* stream,
                    float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    const int channels = d_q + d_k + d_v;
    if (rows >= 16 && (!snap || !snaps)) {
        const bool aligned16 = (((uintptr_t) q | (uintptr_t) k | (uintptr_t) v | (uintptr_t) w | (uintptr_t) out) & 15) == 0;
        if (aligned16 && (d_q & 3) == 0 && (d_k & 3) == 0 && (d_v & 3) == 0) {
            gdp_conv4_silu_rows_f4_kernel<<<dim3(grid(channels >> 2, 256), rows), 256, 0, cs(stream)>>>(
                q, k, v, d_q, d_k, d_v, state, w, out);
        } else {
            gdp_conv4_silu_rows_kernel<<<dim3(grid(channels, 256), rows), 256, 0, cs(stream)>>>(
                q, k, v, d_q, d_k, d_v, state, w, out);
        }
        gdp_conv4_tail_kernel<<<grid(channels, 256), 256, 0, cs(stream)>>>(
            q, k, v, d_q, d_k, d_v, state, rows);
    } else {
        gdp_conv4_silu_kernel<<<grid(channels, 256), 256, 0, cs(stream)>>>(
            q, k, v, d_q, d_k, d_v, state, w, out, rows, snap, stride, snaps);
    }
    ck("gdp_conv4_silu");
}

void gdp_step(const float* mixed, const float* alpha, const float* beta,
              const float* dt, const float* a, float* s,
              const float* gate, const float* o_norm, float* out,
              int d_state, int v_dim, int n_head, int r_steps, int rows,
              float decay_min, float norm_eps, void* stream,
              float* snap, size_t stride, unsigned snaps,
              void* wy_work_k, size_t wy_work_k_bytes,
              void* wy_work_v, size_t wy_work_v_bytes) {
    if (rows <= 0) return;
    if (d_state != 128 || v_dim != 64 || r_steps != 3)
        throw std::invalid_argument("gdp_step: expected d_state=128, v_dim=64, r_steps=3");
    // Write raw delta-product output into out first, then apply gate + per-head RMSNorm in-place!
    if (rows >= 32 && (!snap || !snaps) && use_gdp_mma()) {
        int dev = 0;
        const int n_chunks = (rows + 15) / 16;
        const size_t need_k = (size_t) n_head * (size_t) n_chunks * kWyKChunkElems * sizeof(uint16_t);
        const size_t need_v = (size_t) n_head * (size_t) n_chunks * kWyVChunkBytes;
        static const bool env_wy = [] {
            const char* v = std::getenv("STRATA_NC_GDP_WY");
            return !v || v[0] != '0';
        }();
        bool ran_wy = false;
        if (env_wy && rows >= 64 && wy_work_k && wy_work_v && wy_work_k_bytes >= need_k && wy_work_v_bytes >= need_v &&
            cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) {
            static int wy_cache[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                       -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
            if (wy_cache[dev] < 0) {
                const cudaError_t e1 = cudaFuncSetAttribute(
                    gdp_wy_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(GdpWyPrepSmem));
                const cudaError_t e2 = cudaFuncSetAttribute(
                    gdp_wy_scan_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(GdpWyScanSmem));
                if (e1 != cudaSuccess || e2 != cudaSuccess) (void) cudaGetLastError();
                wy_cache[dev] = (e1 == cudaSuccess && e2 == cudaSuccess) ? 1 : 0;
            }
            if (wy_cache[dev] != 0) {
                gdp_wy_prep_kernel<<<dim3(n_head, n_chunks), dim3(32, 8), sizeof(GdpWyPrepSmem), cs(stream)>>>(
                    mixed, alpha, beta, dt, a, reinterpret_cast<uint16_t*>(wy_work_k),
                    reinterpret_cast<uint8_t*>(wy_work_v), n_head, rows, n_chunks, decay_min);
                gdp_wy_scan_kernel<<<n_head * 4, dim3(32, 8), sizeof(GdpWyScanSmem), cs(stream)>>>(
                    mixed, reinterpret_cast<const uint16_t*>(wy_work_k), reinterpret_cast<const uint8_t*>(wy_work_v),
                    s, out, n_head, rows, n_chunks);
                ran_wy = true;
            }
        }
        if (!ran_wy) {
            bool smem_ok = false;
            static int smem_cache[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                         -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 32) {
                if (smem_cache[dev] < 0) {
                    const cudaError_t e = cudaFuncSetAttribute(
                        gdp_chunk_mma_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(GdpMmaSmem));
                    if (e != cudaSuccess) (void) cudaGetLastError();
                    smem_cache[dev] = (e == cudaSuccess) ? 1 : 0;
                }
                smem_ok = smem_cache[dev] != 0;
            }
            if (smem_ok) {
                gdp_chunk_mma_kernel<<<n_head * 4, dim3(32, 8), sizeof(GdpMmaSmem), cs(stream)>>>(
                    mixed, alpha, beta, dt, a, s, out, n_head, rows, decay_min);
            } else {
                gdp_step_kernel<<<dim3(n_head, 8), dim3(32, 4), 0, cs(stream)>>>(
                    mixed, alpha, beta, dt, a, s, out, n_head, rows, decay_min, snap, stride, snaps);
            }
        }
    } else {
        gdp_step_kernel<<<dim3(n_head, 8), dim3(32, 4), 0, cs(stream)>>>(
            mixed, alpha, beta, dt, a, s, out, n_head, rows, decay_min, snap, stride, snaps);
    }
    gdp_gate_norm_kernel<<<dim3(n_head, rows), 64, 0, cs(stream)>>>(
        out, gate, o_norm, out, n_head, norm_eps);
    ck("gdp_step");
}

void idx_score(const float* q, const float* w, const uint16_t* k_cache,
               float* score, int score_stride, int dim, int n_head,
               int64_t pos, int rows, float scale, void* stream,
               const long long* at, int room) {
    if (rows <= 0) return;
    if (dim != 128 || n_head < 1 || n_head > 8)
        throw std::invalid_argument("idx_score: expected dim=128 and 1 <= n_head <= 8");
    const long long visible = at ? (long long) room : (pos + rows);
    if (visible <= 0) return;
    idx_score_kernel<<<dim3(grid((int) visible, 32), grid(rows, 4)), 256, 0, cs(stream)>>>(
        q, w, k_cache, score, score_stride, n_head, (long long) pos, rows, scale, at);
    ck("idx_score");
}

void idx_score_batch(void* blas, const float* q, const float* w, const uint16_t* k_cache,
                     uint16_t* q_f16, float* work, size_t work_floats,
                     float* score, int score_stride, int dim, int n_head,
                     int64_t pos, int rows, float scale, void* stream) {
    if (rows <= 0) return;
    if (dim != 128 || n_head < 1 || n_head > 8)
        throw std::invalid_argument("idx_score_batch: expected dim=128 and 1 <= n_head <= 8");
    const int n_keys = (int) (pos + rows);
    if (n_keys <= 0) return;
    const int chunk = (int) std::min<size_t>(rows, work_floats / (size_t(n_keys) * (size_t) n_head));
    if (chunk < 1 || !blas) {
        idx_score(q, w, k_cache, score, score_stride, dim, n_head, pos, rows, scale, stream);
        return;
    }
    const size_t q_elems = (size_t) rows * (size_t) n_head * (size_t) dim;
    f32_to_f16_kernel<<<grid((int) q_elems, 256), 256, 0, cs(stream)>>>(q, q_f16, q_elems);
    const float one = 1.0f, zero = 0.0f;
    const cublasHandle_t h = (cublasHandle_t) blas;
    for (int first = 0; first < rows; first += chunk) {
        const int c = std::min(chunk, rows - first);
        const int cur_keys = (int) (pos + first + c);
        const cublasStatus_t st = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N,
            cur_keys, c * n_head, dim,
            &one,
            k_cache, CUDA_R_16F, dim,
            q_f16 + size_t(first) * n_head * dim, CUDA_R_16F, dim,
            &zero,
            work, CUDA_R_32F, cur_keys,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk idx_score_batch cublasGemmEx failed: " + std::to_string((int) st));
        idx_weigh_batch_kernel<<<dim3(grid(cur_keys, 256), c), 256, 0, cs(stream)>>>(
            work, w + size_t(first) * n_head, score + size_t(first) * score_stride,
            score_stride, cur_keys, n_head, (long long) pos + first, scale);
    }
    ck("idx_score_batch");
}

void mqa_attend(const float* q, const uint16_t* k_f16, const uint16_t* v_f16,
                Kvq8 kq8, Kvq8 vq8, const int32_t* sel, int sel_stride, int n_top,
                float* out, int dim, int n_head, float scale, int64_t pos, int rows,
                void* stream, const long long* at) {
    if (rows <= 0) return;
    if (dim != 256 || n_head < 1 || n_head > 32)
        throw std::invalid_argument("mqa_attend: expected dim=256 and 1 <= n_head <= 32");
    if (rows <= 8) {
        mqa_attend_splitk_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            q, k_f16, v_f16, kq8, vq8, sel, sel_stride, n_top, out, n_head, scale, (long long) pos, at);
    } else if (n_head == 16 && use_mqa_mma()) {
        mqa_attend_mma_kernel<<<dim3(1, rows), 256, 0, cs(stream)>>>(
            q, k_f16, v_f16, kq8, vq8, sel, sel_stride, n_top, out, scale, (long long) pos, at);
    } else {
        mqa_attend_kernel<<<dim3(grid(n_head, 16), rows), 256, 0, cs(stream)>>>(
            q, k_f16, v_f16, kq8, vq8, sel, sel_stride, n_top, out, n_head, scale, (long long) pos, at);
    }
    ck("mqa_attend");
}

}  // namespace strata::poly::nc
