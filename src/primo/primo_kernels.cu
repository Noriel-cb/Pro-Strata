// src/primo/primo_kernels.cu - Original "primo" CUDA + HIP kernels (MIT).
//
// Written from scratch for Pro-Strata. Compiles natively under NVCC (sm_75+, Linux/Windows)
// and HIP (RDNA2/3/4 wave32 and gfx906 wave64 via strata's hip_compat headers).
#include "strata/primo/kernels.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::primo {
namespace {

inline void check_launch(const char* name) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        cudaGetLastError();
        throw std::runtime_error(std::string("primo::") + name + ": " + cudaGetErrorString(e));
    }
}

// One threadblock per token t. Threads stripe across float4 columns of [0, n_embd).
// Zero atomicAdd; strict CSR order k = beg..end-1 for bitwise reproducibility.
__global__ void k_moe_round_accum_f4(const float* __restrict__ dx,
                                     const int32_t* __restrict__ tok_off,
                                     const int32_t* __restrict__ row_idx,
                                     const float* __restrict__ row_w,
                                     float* __restrict__ fo,
                                     int n_embd) {
    const int t = (int) blockIdx.x;
    const int beg = tok_off[t];
    const int end = tok_off[t + 1];
    if (beg >= end) return;

    const int n_vec = n_embd >> 2;
    float4* __restrict__ fo4 = reinterpret_cast<float4*>(fo + (size_t) t * n_embd);

    for (int v = (int) threadIdx.x; v < n_vec; v += (int) blockDim.x) {
        float4 acc = fo4[v];
        for (int k = beg; k < end; ++k) {
            const float w = row_w[k];
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(dx + (size_t) row_idx[k] * n_embd);
            const float4 d = src4[v];
            acc.x = fmaf(w, d.x, acc.x);
            acc.y = fmaf(w, d.y, acc.y);
            acc.z = fmaf(w, d.z, acc.z);
            acc.w = fmaf(w, d.w, acc.w);
        }
        fo4[v] = acc;
    }

    // Scalar tail when n_embd is not a multiple of 4 (never executed for standard models)
    const int tail_start = n_vec << 2;
    for (int c = tail_start + (int) threadIdx.x; c < n_embd; c += (int) blockDim.x) {
        float acc = fo[(size_t) t * n_embd + c];
        for (int k = beg; k < end; ++k) {
            acc = fmaf(row_w[k], dx[(size_t) row_idx[k] * n_embd + c], acc);
        }
        fo[(size_t) t * n_embd + c] = acc;
    }
}

__global__ void k_moe_round_accum_scalar(const float* __restrict__ dx,
                                         const int32_t* __restrict__ tok_off,
                                         const int32_t* __restrict__ row_idx,
                                         const float* __restrict__ row_w,
                                         float* __restrict__ fo,
                                         int n_embd) {
    const int t = (int) blockIdx.x;
    const int beg = tok_off[t];
    const int end = tok_off[t + 1];
    if (beg >= end) return;

    float* __restrict__ dst = fo + (size_t) t * n_embd;
    for (int c = (int) threadIdx.x; c < n_embd; c += (int) blockDim.x) {
        float acc = dst[c];
        for (int k = beg; k < end; ++k) {
            acc = fmaf(row_w[k], dx[(size_t) row_idx[k] * n_embd + c], acc);
        }
        dst[c] = acc;
    }
}

// Shared-memory block reduction (portable across CUDA warp32, HIP wave32, and HIP wave64).
constexpr int kNormThreads = 256;

__global__ void k_fused_add_rmsnorm(float* __restrict__ residual,
                                    const float* __restrict__ delta,
                                    const float* __restrict__ weight,
                                    float* __restrict__ out,
                                    int n_embd,
                                    float eps) {
    __shared__ float smem[kNormThreads];
    const int row = (int) blockIdx.x;
    const size_t base = (size_t) row * n_embd;
    float* __restrict__ res = residual + base;
    const float* __restrict__ del = delta + base;
    float* __restrict__ dst = out + base;

    const bool vec4 = (n_embd & 3) == 0 &&
                      (((uintptr_t) res | (uintptr_t) del | (uintptr_t) dst) & 15u) == 0 &&
                      (!weight || (((uintptr_t) weight) & 15u) == 0);

    float sum_sq = 0.f;
    if (vec4) {
        const int nv = n_embd >> 2;
        float4* __restrict__ res4 = reinterpret_cast<float4*>(res);
        const float4* __restrict__ del4 = reinterpret_cast<const float4*>(del);
        for (int v = (int) threadIdx.x; v < nv; v += kNormThreads) {
            float4 a = res4[v];
            const float4 b = del4[v];
            a.x += b.x;
            a.y += b.y;
            a.z += b.z;
            a.w += b.w;
            res4[v] = a;
            sum_sq = fmaf(a.x, a.x, sum_sq);
            sum_sq = fmaf(a.y, a.y, sum_sq);
            sum_sq = fmaf(a.z, a.z, sum_sq);
            sum_sq = fmaf(a.w, a.w, sum_sq);
        }
    } else {
        for (int c = (int) threadIdx.x; c < n_embd; c += kNormThreads) {
            const float v = res[c] + del[c];
            res[c] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    smem[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = kNormThreads >> 1; stride > 0; stride >>= 1) {
        if ((int) threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(smem[0] / (float) n_embd + eps);

    if (vec4) {
        const int nv = n_embd >> 2;
        const float4* __restrict__ res4 = reinterpret_cast<const float4*>(res);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
        if (weight) {
            const float4* __restrict__ w4 = reinterpret_cast<const float4*>(weight);
            for (int v = (int) threadIdx.x; v < nv; v += kNormThreads) {
                const float4 a = res4[v];
                const float4 w = w4[v];
                dst4[v] = make_float4(a.x * inv * w.x, a.y * inv * w.y, a.z * inv * w.z, a.w * inv * w.w);
            }
        } else {
            for (int v = (int) threadIdx.x; v < nv; v += kNormThreads) {
                const float4 a = res4[v];
                dst4[v] = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
            }
        }
    } else {
        for (int c = (int) threadIdx.x; c < n_embd; c += kNormThreads) {
            const float w = weight ? weight[c] : 1.f;
            dst[c] = res[c] * inv * w;
        }
    }
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// 128-bit load (8 x uint16_t) -> two 128-bit stores (2 x float4).
__global__ void k_bf16_to_f32_vec8(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n_vec8) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    const uint4 packed = reinterpret_cast<const uint4*>(src)[idx];
    float4 lo, hi;
    lo.x = __uint_as_float((packed.x & 0xFFFFu) << 16);
    lo.y = __uint_as_float(packed.x & 0xFFFF0000u);
    lo.z = __uint_as_float((packed.y & 0xFFFFu) << 16);
    lo.w = __uint_as_float(packed.y & 0xFFFF0000u);
    hi.x = __uint_as_float((packed.z & 0xFFFFu) << 16);
    hi.y = __uint_as_float(packed.z & 0xFFFF0000u);
    hi.z = __uint_as_float((packed.w & 0xFFFFu) << 16);
    hi.w = __uint_as_float(packed.w & 0xFFFF0000u);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(dst);
    out4[idx * 2] = lo;
    out4[idx * 2 + 1] = hi;
}

__global__ void k_bf16_to_f32_tail(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t offset, size_t n) {
    const size_t i = offset + (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_bits_to_f32(src[i]);
}

__global__ void k_add_vec_f4(float* __restrict__ dst, const float* __restrict__ src, size_t n_vec4) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec4) return;
    float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
    float4 a = d4[i];
    const float4 b = s4[i];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    d4[i] = a;
}

__global__ void k_add_vec_tail(float* __restrict__ dst, const float* __restrict__ src, size_t offset, size_t n) {
    const size_t i = offset + (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_qsa_kv_append_f16_batch(uint16_t* __restrict__ k_pool,
                                          uint16_t* __restrict__ v_pool,
                                          const int32_t* __restrict__ page_table,
                                          int64_t pos0,
                                          const float* __restrict__ kcur,
                                          const float* __restrict__ vcur,
                                          int kv_heads,
                                          int head_dim,
                                          int page_size) {
    const int tok = (int) blockIdx.y;
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int stride = kv_heads * head_dim;
    if (i >= stride) return;
    const int64_t pos = pos0 + tok;
    const int64_t page = (int64_t) page_table[pos / page_size];
    if (page < 0) return;
    const int h = i / head_dim;
    const int d = i - h * head_dim;
    const int64_t row = (page * kv_heads + h) * page_size + (pos % page_size);
    const size_t src_idx = (size_t) tok * (size_t) stride + (size_t) i;
    k_pool[row * head_dim + d] = strata::kernels::f16_from_f32(kcur[src_idx]);
    v_pool[row * head_dim + d] = strata::kernels::f16_from_f32(vcur[src_idx]);
}

__global__ void k_mtp_pack_eh(const float* __restrict__ en,
                              const float* __restrict__ hn,
                              float* __restrict__ out,
                              int n_embd,
                              int hc) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= n_embd) return;
    const int row = (int) blockIdx.y;   // t * hc + c
    const int t = row / hc;
    float* dst = out + (size_t) row * (size_t) (2 * n_embd);
    dst[d] = en[(size_t) t * (size_t) n_embd + (size_t) d];
    dst[n_embd + d] = hn[(size_t) row * (size_t) n_embd + (size_t) d];
}

__global__ void k_dflash_store_h4_f16(const float* __restrict__ src, int src_stride,
                                      uint16_t* __restrict__ dst, int64_t pos0, int slot_idx, int n_embd) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= n_embd) return;
    const int t = (int) blockIdx.y;
    const size_t dst_off = ((size_t) (pos0 + t) * 4u + (size_t) slot_idx) * (size_t) n_embd + (size_t) d;
    dst[dst_off] = strata::kernels::f16_from_f32(src[(size_t) t * (size_t) src_stride + (size_t) d]);
}

__global__ void k_dflash_mix_ctx_f16(const uint16_t* __restrict__ h4, const float* __restrict__ w4,
                                     float* __restrict__ out, int n_embd) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (d >= n_embd) return;
    const int t = (int) blockIdx.y;
    const uint16_t* base = h4 + (size_t) t * 4u * (size_t) n_embd + (size_t) d;
    const float w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];
    const float v0 = strata::kernels::f32_from_f16(base[0]);
    const float v1 = strata::kernels::f32_from_f16(base[(size_t) n_embd]);
    const float v2 = strata::kernels::f32_from_f16(base[(size_t) 2 * (size_t) n_embd]);
    const float v3 = strata::kernels::f32_from_f16(base[(size_t) 3 * (size_t) n_embd]);
    out[(size_t) t * (size_t) n_embd + (size_t) d] = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3;
}

__device__ __forceinline__ float primo_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#if defined(__HIP_PLATFORM_AMD__)
        v += __shfl_xor(v, off, 32);
#else
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off, 32);
#endif
    }
    return v;
}

// One 32-lane warp per (block_pos, head); supports head_dim up to 256 (8 floats/lane in registers).
__global__ void k_dflash_attend(const float* __restrict__ q,
                                const uint16_t* __restrict__ k_ctx,
                                const uint16_t* __restrict__ v_ctx,
                                const float* __restrict__ k_self,
                                const float* __restrict__ v_self,
                                float* __restrict__ out,
                                int64_t n_past, int n_block, int swa_window,
                                int n_head, int n_kv, int head_dim, float scale) {
    const int lane = (int) threadIdx.x;
    const int bh = (int) blockIdx.x;
    const int b = bh / n_head;
    const int h = bh - b * n_head;
    const int kvh = h / (n_head / n_kv);
    const int kv_stride = n_kv * head_dim;
    const float* qp = q + (size_t) bh * (size_t) head_dim;

    float qv[8];
    float acc[8];
    const int iters = (head_dim + 31) >> 5;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 32 + lane;
        qv[i] = (d < head_dim) ? qp[d] * scale : 0.f;
        acc[i] = 0.f;
    }

    float m_val = -1e30f;
    float l_val = 0.f;

    const int64_t p0 = (swa_window > 0 && n_past + b + 1 > (int64_t) swa_window)
                           ? (n_past + b + 1 - (int64_t) swa_window)
                           : 0;
    for (int64_t p = p0; p < n_past; ++p) {
        const size_t koff = (size_t) p * (size_t) kv_stride + (size_t) kvh * (size_t) head_dim;
        const uint16_t* kp = k_ctx + koff;
        const uint16_t* vp = v_ctx + koff;
        float dot = 0.f;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dot += qv[i] * strata::kernels::f32_from_f16(kp[d]);
        }
        dot = primo_warp_sum32(dot);
        const float m_new = fmaxf(m_val, dot);
        const float alpha = expf(m_val - m_new);
        const float beta = expf(dot - m_new);
        l_val = l_val * alpha + beta;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) acc[i] = acc[i] * alpha + beta * strata::kernels::f32_from_f16(vp[d]);
        }
        m_val = m_new;
    }

    for (int s = 0; s < n_block; ++s) {
        const size_t koff = (size_t) s * (size_t) kv_stride + (size_t) kvh * (size_t) head_dim;
        const float* kp = k_self + koff;
        const float* vp = v_self + koff;
        float dot = 0.f;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dot += qv[i] * kp[d];
        }
        dot = primo_warp_sum32(dot);
        const float m_new = fmaxf(m_val, dot);
        const float alpha = expf(m_val - m_new);
        const float beta = expf(dot - m_new);
        l_val = l_val * alpha + beta;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) acc[i] = acc[i] * alpha + beta * vp[d];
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

__global__ void k_dspark_pack_z(const float* __restrict__ state,
                                const uint16_t* __restrict__ w1_bf16,
                                int32_t prev_tok,
                                const float* __restrict__ h_out,
                                const float* __restrict__ markov_ctx,
                                float* __restrict__ z_out,
                                int rank, int n_embd, int order_mode) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int total = 2 * rank + 2 * n_embd;
    if (i >= total) return;
    const uint16_t* emb_row = w1_bf16 + (size_t) prev_tok * (size_t) rank;
    if (order_mode == 1) {
        // [state, prev_emb, markov_ctx, h_out]
        if (i < rank) z_out[i] = state[i];
        else if (i < 2 * rank) z_out[i] = bf16_bits_to_f32(emb_row[i - rank]);
        else if (i < 2 * rank + n_embd) z_out[i] = markov_ctx[i - 2 * rank];
        else z_out[i] = h_out[i - 2 * rank - n_embd];
    } else if (order_mode == 2) {
        // [prev_emb, state, h_out, markov_ctx]
        if (i < rank) z_out[i] = bf16_bits_to_f32(emb_row[i]);
        else if (i < 2 * rank) z_out[i] = state[i - rank];
        else if (i < 2 * rank + n_embd) z_out[i] = h_out[i - 2 * rank];
        else z_out[i] = markov_ctx[i - 2 * rank - n_embd];
    } else {
        // Default 0: [state, prev_emb, h_out, markov_ctx]
        if (i < rank) z_out[i] = state[i];
        else if (i < 2 * rank) z_out[i] = bf16_bits_to_f32(emb_row[i - rank]);
        else if (i < 2 * rank + n_embd) z_out[i] = h_out[i - 2 * rank];
        else z_out[i] = markov_ctx[i - 2 * rank - n_embd];
    }
}

__global__ void k_dspark_rnn_step(float* __restrict__ state,
                                  const float* __restrict__ proj,
                                  const float* __restrict__ bias,
                                  float* __restrict__ out_vec,
                                  int rank) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= rank) return;
    const float g_raw = proj[i] + (bias ? bias[i] : 0.f);
    const float c_raw = proj[rank + i] + (bias ? bias[rank + i] : 0.f);
    const float o_raw = proj[2 * rank + i] + (bias ? bias[2 * rank + i] : 0.f);
    const float g = 1.f / (1.f + expf(-g_raw));
    const float c = tanhf(c_raw);
    state[i] = g * state[i] + (1.f - g) * c;
    out_vec[i] = tanhf(o_raw);
}

__global__ void k_dspark_add_bias_vec(float* __restrict__ logits,
                                      const float* __restrict__ delta,
                                      const float* __restrict__ bias,
                                      int n) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) logits[i] += delta[i] + (bias ? bias[i] : 0.f);
}

}  // namespace

void moe_round_accum(const float* dx, const int32_t* tok_off, const int32_t* row_idx,
                     const float* row_w, float* fo, int n_embd, int n_tok, void* stream) {
    if (n_tok <= 0 || n_embd <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned = (n_embd & 3) == 0 &&
                         (((uintptr_t) dx | (uintptr_t) fo) & 15u) == 0;
    const int threads = 256;
    if (aligned) {
        k_moe_round_accum_f4<<<(unsigned) n_tok, (unsigned) threads, 0, st>>>(dx, tok_off, row_idx, row_w, fo, n_embd);
    } else {
        k_moe_round_accum_scalar<<<(unsigned) n_tok, (unsigned) threads, 0, st>>>(dx, tok_off, row_idx, row_w, fo, n_embd);
    }
    check_launch("moe_round_accum");
}

void fused_add_rmsnorm(float* residual, const float* delta, const float* weight, float* out,
                       int n_embd, int n_rows, float eps, void* stream) {
    if (n_rows <= 0 || n_embd <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_fused_add_rmsnorm<<<(unsigned) n_rows, (unsigned) kNormThreads, 0, st>>>(residual, delta, weight, out, n_embd, eps);
    check_launch("fused_add_rmsnorm");
}

void bf16_to_f32_vec(const uint16_t* src, float* dst, size_t n, void* stream) {
    if (n == 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned = (((uintptr_t) src | (uintptr_t) dst) & 15u) == 0;
    size_t done = 0;
    if (aligned && n >= 8) {
        const size_t n_vec8 = n >> 3;
        const unsigned threads = 256;
        const unsigned blocks = (unsigned) ((n_vec8 + threads - 1) / threads);
        k_bf16_to_f32_vec8<<<blocks, threads, 0, st>>>(src, dst, n_vec8);
        done = n_vec8 << 3;
    }
    if (done < n) {
        const size_t rem = n - done;
        const unsigned threads = 256;
        const unsigned blocks = (unsigned) ((rem + threads - 1) / threads);
        k_bf16_to_f32_tail<<<blocks, threads, 0, st>>>(src, dst, done, n);
    }
    check_launch("bf16_to_f32_vec");
}

void add_vec_f32(float* dst, const float* src, size_t n, void* stream) {
    if (n == 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const bool aligned = (((uintptr_t) dst | (uintptr_t) src) & 15u) == 0;
    size_t done = 0;
    if (aligned && n >= 4) {
        const size_t n_vec4 = n >> 2;
        const unsigned threads = 256;
        const unsigned blocks = (unsigned) ((n_vec4 + threads - 1) / threads);
        k_add_vec_f4<<<blocks, threads, 0, st>>>(dst, src, n_vec4);
        done = n_vec4 << 2;
    }
    if (done < n) {
        const size_t rem = n - done;
        const unsigned threads = 256;
        const unsigned blocks = (unsigned) ((rem + threads - 1) / threads);
        k_add_vec_tail<<<blocks, threads, 0, st>>>(dst, src, done, n);
    }
    check_launch("add_vec_f32");
}

void qsa_kv_append_f16_batch(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table,
                             int64_t pos0, int n_tok, const float* kcur, const float* vcur,
                             int kv_heads, int head_dim, int page_size, void* stream) {
    if (n_tok <= 0 || kv_heads <= 0 || head_dim <= 0 || page_size <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int stride = kv_heads * head_dim;
    const unsigned threads = 256;
    const unsigned bx = (unsigned) ((stride + (int) threads - 1) / (int) threads);
    k_qsa_kv_append_f16_batch<<<dim3(bx, (unsigned) n_tok), threads, 0, st>>>(
        k_pool, v_pool, page_table, pos0, kcur, vcur, kv_heads, head_dim, page_size);
    check_launch("qsa_kv_append_f16_batch");
}

void mtp_pack_eh(const float* en, const float* hn, float* out, int n_embd, int hc, int n_tok, void* stream) {
    if (n_tok <= 0 || hc <= 0 || n_embd <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned threads = 256;
    const unsigned bx = (unsigned) ((n_embd + (int) threads - 1) / (int) threads);
    k_mtp_pack_eh<<<dim3(bx, (unsigned) (n_tok * hc)), threads, 0, st>>>(en, hn, out, n_embd, hc);
    check_launch("mtp_pack_eh");
}

void dflash_store_h4_f16(const float* src, int src_stride, uint16_t* dst, int64_t pos0, int slot_idx,
                         int n_embd, int n_tok, void* stream) {
    if (n_tok <= 0 || n_embd <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned threads = 256;
    const unsigned bx = (unsigned) ((n_embd + (int) threads - 1) / (int) threads);
    k_dflash_store_h4_f16<<<dim3(bx, (unsigned) n_tok), threads, 0, st>>>(src, src_stride, dst, pos0, slot_idx, n_embd);
    check_launch("dflash_store_h4_f16");
}

void dflash_mix_ctx_f16(const uint16_t* h4, const float* w4, float* out, int n_embd, int n_tok, void* stream) {
    if (n_tok <= 0 || n_embd <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned threads = 256;
    const unsigned bx = (unsigned) ((n_embd + (int) threads - 1) / (int) threads);
    k_dflash_mix_ctx_f16<<<dim3(bx, (unsigned) n_tok), threads, 0, st>>>(h4, w4, out, n_embd);
    check_launch("dflash_mix_ctx_f16");
}

void dflash_attend(const float* q, const uint16_t* k_ctx, const uint16_t* v_ctx,
                   const float* k_self, const float* v_self, float* out,
                   int64_t n_past, int n_block, int swa_window,
                   int n_head, int n_kv, int head_dim, float scale, void* stream) {
    if (n_block <= 0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_dflash_attend<<<(unsigned) (n_block * n_head), 32u, 0, st>>>(
        q, k_ctx, v_ctx, k_self, v_self, out, n_past, n_block, swa_window, n_head, n_kv, head_dim, scale);
    check_launch("dflash_attend");
}

void dspark_pack_z(const float* state, const uint16_t* markov_w1_bf16, int32_t prev_tok,
                   const float* h_out, const float* markov_ctx, float* z_out,
                   int rank, int n_embd, int order_mode, void* stream) {
    const int total = 2 * rank + 2 * n_embd;
    if (total <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned threads = 256;
    const unsigned blocks = (unsigned) ((total + (int) threads - 1) / (int) threads);
    k_dspark_pack_z<<<blocks, threads, 0, st>>>(state, markov_w1_bf16, prev_tok, h_out, markov_ctx, z_out, rank, n_embd, order_mode);
    check_launch("dspark_pack_z");
}

void dspark_rnn_step(float* state, const float* proj, const float* bias, float* out_vec, int rank, void* stream) {
    if (rank <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned threads = 256;
    const unsigned blocks = (unsigned) ((rank + (int) threads - 1) / (int) threads);
    k_dspark_rnn_step<<<blocks, threads, 0, st>>>(state, proj, bias, out_vec, rank);
    check_launch("dspark_rnn_step");
}

void dspark_add_bias_vec(float* logits, const float* delta, const float* bias, int n, void* stream) {
    if (n <= 0) return;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned threads = 256;
    const unsigned blocks = (unsigned) ((n + (int) threads - 1) / (int) threads);
    k_dspark_add_bias_vec<<<blocks, threads, 0, st>>>(logits, delta, bias, n);
    check_launch("dspark_add_bias_vec");
}

}  // namespace strata::primo
