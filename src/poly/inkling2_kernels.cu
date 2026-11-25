// src/poly/inkling2_kernels.cu - Inkling 2's own kernels (inkling2_kernels.hpp).  Written for correctness first: each
// is the float form of a stage of inkling_ref.cpp, which is llama.cpp's inkling2 graph.
#include "inkling2_kernels.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::poly::ink {
namespace {

constexpr int kNcMax = 8;   // the convolution's taps a kernel holds in registers; load() refuses more
constexpr int kQueriesMax = 4;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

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
            w[q][k] = w[q][k] / z * rs[k];   // the weight of state k's raw values: softmax weight times its norm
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

__global__ void control_kernel(float* cur, int cs_, const float* msg, int ms, const float* gain, const float* forget,
                               int n, int rows) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t) n * rows) return;
    const size_t t = j / n, i = j % n;
    float& c = cur[t * cs_ + i];
    const float g = tanhf(gain[j]), f = tanhf(forget[j]);
    c = c - f * c + g * msg[t * ms + i];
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

// Value idx of cache row `row` (n values a row) in one side's format (KvSide).  kF16 reads the half as before.
template <int F>
__device__ __forceinline__ float kv_at(const void* __restrict__ code, const uint16_t* __restrict__ scale, long long row,
                                       int n, int idx) {
    if constexpr (F == kF16) {
        return __half2float(((const __half*) code)[(size_t) row * n + idx]);
    } else {
        // the card's own conversion (exact for every half, as the software one in f16_bits.hpp, which branches)
        const float d = __half2float(__ushort_as_half(scale[(size_t) row * (n / 32) + idx / 32]));
        if constexpr (F == kQ8) {
            return (float) ((const int8_t*) code)[(size_t) row * n + idx] * d;
        } else {
            const uint8_t b = ((const uint8_t*) code)[(size_t) row * (n / 2) + (size_t) (idx / 32) * 16 + (idx & 15)];
            return (float) (((idx & 31) < 16 ? (b & 15) : (b >> 4)) - 8) * d;
        }
    }
}

// The scores of a chunk of tokens: a warp a key.  score[tc][h][j] for the key at kbase + j.
template <int KF>
__global__ void score_kernel(const float* __restrict__ q, const float* __restrict__ r, const float* __restrict__ sink,
                             const float* __restrict__ rb, int ext, const void* __restrict__ kc,
                             const uint16_t* __restrict__ ks, long long pos0,
                             int t0, long long kbase, int nkeys, int window, float* score, int heads, int kvh, int dim,
                             int nrel, float scale, const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * (blockDim.x >> 5) + warp;
    const int h = blockIdx.y, tc = blockIdx.z, t = t0 + tc;
    if (j >= nkeys) return;
    long long p = pos0 + t;
    if (at) {   // a recorded launch: the chunk's keys from its first token's position, as attend() takes them
        const long long first = at[2 * t0];
        kbase = window > 0 ? (first - window + 1 > 0 ? first - window + 1 : 0) : 0;
        p = at[2 * t];
        if (j >= at[2 * (t0 + (int) gridDim.z - 1)] + 1 - kbase) return;   // past the keys the chunk sees
    }
    const long long kp = kbase + j, d = p - kp;
    float* out = score + ((size_t) tc * heads + h) * nkeys + j;
    if (d < 0 || (window > 0 && d >= window)) {
        if (lane == 0) *out = neg_inf();
        return;
    }
    const int hk = h / (heads / kvh);
    const float* qq = q + (size_t) t * heads * dim + (size_t) h * dim;
    float s = 0.f;
    for (int i = lane; i < dim; i += 32) s += qq[i] * kv_at<KF>(kc, ks, kp, kvh * dim, hk * dim + i);
    s = warp_sum(s);
    float b = 0.f;
    if (d < ext) {
        const float* rr = r + (size_t) t * heads * nrel + (size_t) h * nrel;
        const float* row = rb + (size_t) d * nrel;
        for (int i = lane; i < nrel; i += 32) b += rr[i] * row[i];
        b = warp_sum(b);
    }
    // the bias as llama.cpp's flash attention gets it: in the F16 mask
    const float bias = __half2float(__float2half_rn(b - sink[(size_t) t * heads + h]));
    if (lane == 0) *out = s * scale + bias;
}

// A token's head a block, a value of the head a thread: the softmax with the zero sink, then the values.
template <int VF>
__global__ void pv_kernel(float* score, int nkeys, long long kbase, const void* __restrict__ vc,
                          const uint16_t* __restrict__ vs, int heads, int kvh,
                          int dim, float* out, int t0, long long pos0, int window, const long long* __restrict__ at) {
    __shared__ float part[32];
    const int h = blockIdx.x, tc = blockIdx.y, t = t0 + tc;
    float* sr = score + ((size_t) tc * heads + h) * nkeys;
    long long p = pos0 + t;
    if (at) {   // as score_kernel
        const long long first = at[2 * t0];
        kbase = window > 0 ? (first - window + 1 > 0 ? first - window + 1 : 0) : 0;
        p = at[2 * t];
    }
    const long long lo = window > 0 ? (p - window + 1 > kbase ? p - window + 1 : kbase) : kbase;
    const int jlo = (int) (lo - kbase), jhi = (int) (p - kbase);   // inclusive
    float m = 0.f;   // the sink's logit, 0, takes part in the max
    for (int j = jlo + threadIdx.x; j <= jhi; j += blockDim.x) m = fmaxf(m, sr[j]);
    m = block_max(m, part);
    float z = 0.f;
    for (int j = jlo + threadIdx.x; j <= jhi; j += blockDim.x) {
        const float e = expf(sr[j] - m);
        sr[j] = e;
        z += e;
    }
    z = block_sum(z, part) + expf(-m);   // block_sum's barriers also make the weights visible to every thread
    const int hk = h / (heads / kvh);
    const int i = threadIdx.x;
    if (i >= dim) return;
    float acc = 0.f;
    for (int j = jlo; j <= jhi; ++j) acc += sr[j] * kv_at<VF>(vc, vs, kbase + j, kvh * dim, hk * dim + i);
    out[(size_t) t * heads * dim + (size_t) h * dim + i] = acc / z;
}

__global__ void finish_kernel(float* l, int nv, int nreal, size_t total, float cap) {
    const size_t j = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    if ((int) (j % nv) >= nreal) l[j] = -1e30f;   // the padding rows of the output matrix: never picked
    else if (cap > 0.f) l[j] = cap * tanhf(l[j] / cap);
}

unsigned blocks_for(size_t n, int per) { return (unsigned) ((n + per - 1) / per); }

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

void control_apply(float* cur, int cur_stride, const float* msg, int msg_stride, const float* gain,
                   const float* forget, int n, int rows, void* stream) {
    const size_t total = (size_t) n * rows;
    if (!total) return;
    control_kernel<<<blocks_for(total, 256), 256, 0, cs(stream)>>>(cur, cur_stride, msg, msg_stride, gain, forget, n,
                                                                   rows);
    check("control");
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

void attend(const float* q, const float* r, const float* sink, const float* rel_bias, int ext, KvSide kc,
            KvSide vc, int64_t pos0, int rows, int window, float* out, int heads, int kv_heads, int dim,
            int n_rel, float scale, float* score, size_t score_floats, void* stream, const long long* at,
            int sized) {
    if (dim > 1024 || dim % 32 || heads % kv_heads) throw std::logic_error("inkling2 attend: bad shape");
    for (const KvSide* s : {&kc, &vc})
        if (s->fmt < kF16 || s->fmt > kQ4 || (s->fmt != kF16 && !s->scale))
            throw std::logic_error("inkling2 attend: bad cache format");
    const auto scores = [&](dim3 g, int64_t kbase, int nkeys, int t0) {
#define INK_SCORE(F)                                                                                                    \
    score_kernel<F><<<g, 256, 0, cs(stream)>>>(q, r, sink, rel_bias, ext, kc.code, kc.scale, (long long) pos0, t0,      \
                                               (long long) kbase, nkeys, window, score, heads, kv_heads, dim, n_rel,    \
                                               scale, at)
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
                                                dim, out, t0, (long long) pos0, window, at)
        if (vc.fmt == kQ8) INK_VALUES(kQ8);
        else if (vc.fmt == kQ4) INK_VALUES(kQ4);
        else INK_VALUES(kF16);
#undef INK_VALUES
    };
    if (at && sized < 1) throw std::logic_error("inkling2 attend: a recorded launch needs its size");
    for (int t0 = 0; t0 < rows;) {
        int c = rows - t0;
        int64_t kbase = 0, nkeys = sized;
        if (at) {   // a recorded launch: chunks by the size it is recorded for; the kernels find kbase themselves
            while (c > 1 && (size_t) c * heads * (size_t) sized > score_floats) c = (c + 1) / 2;
        } else {
            const int64_t first = pos0 + t0;
            kbase = window > 0 ? std::max<int64_t>(0, first - window + 1) : 0;
            // the chunk's tokens see the keys from kbase to their last one's position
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
__global__ void situ_kernel(const float* __restrict__ gu, float* __restrict__ h, int n_ff, SituGroups g, float beta,
                            float linear_beta) {
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ff) return;
    float s = 1.f;
    for (int k = 0; k < g.n; ++k)
        if (r >= g.start[k] && r < g.start[k + 1]) {
            s = g.scale[k];
            break;
        }
    float a = gu[(size_t) r * 2 * n_ff + i], b = gu[(size_t) r * 2 * n_ff + n_ff + i];
    if (s != 1.f) {
        a *= s;
        b *= s;
    }
    const float act = beta * tanhf(a / beta) / (1.f + expf(-a));
    const float lin = linear_beta > 0.f ? linear_beta * tanhf(b / linear_beta) : b;
    h[(size_t) r * n_ff + i] = act * lin;
}
}  // namespace

void situ_rows(const float* gu, float* h, int n_ff, int rows, const SituGroups& g, float beta, float linear_beta,
               void* stream) {
    if (rows <= 0) return;
    if (g.n < 1 || g.n > kSituGroups || g.start[0] != 0 || g.start[g.n] != rows)
        throw std::logic_error("inkling2 situ_rows: the groups do not cover the rows");
    situ_kernel<<<dim3(blocks_for((size_t) n_ff, 256), (unsigned) rows), 256, 0, cs(stream)>>>(gu, h, n_ff, g, beta,
                                                                                          linear_beta);
    check("situ_rows");
}

namespace {
// situ_kernel's math, the scale found by the row's expert
__global__ void situ_ids_kernel(const float* __restrict__ gu, float* __restrict__ h, int n_ff,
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
    h[(size_t) r * n_ff + i] = act * lin;
}
}  // namespace

void situ_rows_ids(const float* gu, float* h, int n_ff, int rows, const int32_t* ids, const float* scale, float beta,
                   float linear_beta, void* stream) {
    if (rows <= 0) return;
    if (rows > 65535) throw std::logic_error("inkling2 situ_rows_ids: more than 65535 rows");
    situ_ids_kernel<<<dim3(blocks_for((size_t) n_ff, 256), (unsigned) rows), 256, 0, cs(stream)>>>(gu, h, n_ff, ids, scale,
                                                                                              beta, linear_beta);
    check("situ_rows_ids");
}

void finish_logits(float* logits, int n_vocab, int n_real, int rows, float cap, void* stream) {
    const size_t total = (size_t) n_vocab * rows;
    if (!total) return;
    finish_kernel<<<blocks_for(total, 256), 256, 0, cs(stream)>>>(logits, n_vocab, n_real, total, cap);
    check("finish_logits");
}

// ---- DFlash / DSpark drafter (a separate draft file, dspark-Inkling-2-Mini-*.gguf).  From converge/phase1's 07cc156,
// where they sat in the primo library; here they are Inkling's own, so the drafter needs nothing of primo.
namespace {

__global__ void dflash_store_kernel(const float* __restrict__ src, int src_stride, uint16_t* __restrict__ dst,
                                    long long pos0, int slot, int n_embd) {
    const int d = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= n_embd) return;
    const int t = (int) blockIdx.y;
    const size_t off = ((size_t) (pos0 + t) * 4u + (size_t) slot) * (size_t) n_embd + (size_t) d;
    dst[off] = strata::kernels::f16_from_f32(src[(size_t) t * (size_t) src_stride + (size_t) d]);
}

__global__ void dflash_mix_kernel(const uint16_t* __restrict__ h4, const float* __restrict__ w4, float* __restrict__ out,
                                  int n_embd) {
    const int d = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= n_embd) return;
    const int t = (int) blockIdx.y;
    const uint16_t* base = h4 + (size_t) t * 4u * (size_t) n_embd + (size_t) d;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) s += w4[k] * strata::kernels::f32_from_f16(base[(size_t) k * (size_t) n_embd]);
    out[(size_t) t * (size_t) n_embd + (size_t) d] = s;
}

// A 32-lane warp a (block position, head), head_dim up to 256 (8 floats a lane); online softmax over the windowed
// fp16 context and then the block's own fp32 keys, every block position seeing every other (not causal).
__global__ void dflash_attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_ctx,
                                     const uint16_t* __restrict__ v_ctx, const float* __restrict__ k_self,
                                     const float* __restrict__ v_self, float* __restrict__ out, long long n_past,
                                     int n_block, int swa_window, int n_head, int n_kv, int head_dim, float scale) {
    const int lane = (int) threadIdx.x;
    const int bh = (int) blockIdx.x;
    const int b = bh / n_head;
    const int h = bh - b * n_head;
    const int kvh = h / (n_head / n_kv);
    const int kv_stride = n_kv * head_dim;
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
    const long long p0 = swa_window > 0 && n_past + b + 1 > (long long) swa_window ? n_past + b + 1 - swa_window : 0;
    for (long long p = p0; p < n_past; ++p) {
        const size_t off = (size_t) p * (size_t) kv_stride + (size_t) kvh * (size_t) head_dim;
        float dot = 0.f;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) dot += qv[i] * strata::kernels::f32_from_f16(k_ctx[off + d]);
        }
        dot = warp_sum(dot);
        const float m_new = fmaxf(m_val, dot), alpha = expf(m_val - m_new), beta = expf(dot - m_new);
        l_val = l_val * alpha + beta;
        for (int i = 0; i < iters; ++i) {
            const int d = i * 32 + lane;
            if (d < head_dim) acc[i] = acc[i] * alpha + beta * strata::kernels::f32_from_f16(v_ctx[off + d]);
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

// z = [state (rank), markov_w1[prev] (rank, bf16), h_out (n_embd), markov_ctx (n_embd)]
__global__ void dspark_pack_kernel(const float* __restrict__ state, const uint16_t* __restrict__ w1, int prev,
                                   const float* __restrict__ h_out, const float* __restrict__ ctx, float* __restrict__ z,
                                   int rank, int n_embd) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= 2 * rank + 2 * n_embd) return;
    if (i < rank) z[i] = state[i];
    else if (i < 2 * rank) z[i] = strata::kernels::f32_from_bf16(w1[(size_t) prev * (size_t) rank + (size_t) (i - rank)]);
    else if (i < 2 * rank + n_embd) z[i] = h_out[i - 2 * rank];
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

__global__ void dspark_bias_kernel(float* __restrict__ logits, const float* __restrict__ delta,
                                   const float* __restrict__ bias, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) logits[i] += delta[i] + (bias ? bias[i] : 0.f);
}

}  // namespace

void dflash_store_h4(const float* src, int src_stride, uint16_t* dst, int64_t pos0, int slot, int n_embd, int rows,
                     void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    if (slot < 0 || slot > 3 || rows > 65535) throw std::logic_error("inkling2 dflash_store_h4: bad slot or rows");
    dflash_store_kernel<<<dim3(blocks_for((size_t) n_embd, 256), (unsigned) rows), 256, 0, cs(stream)>>>(
        src, src_stride, dst, (long long) pos0, slot, n_embd);
    check("dflash_store_h4");
}

void dflash_mix_h4(const uint16_t* h4, const float* w4, float* out, int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    if (rows > 65535) throw std::logic_error("inkling2 dflash_mix_h4: more than 65535 rows");
    dflash_mix_kernel<<<dim3(blocks_for((size_t) n_embd, 256), (unsigned) rows), 256, 0, cs(stream)>>>(h4, w4, out,
                                                                                                       n_embd);
    check("dflash_mix_h4");
}

void dflash_attend(const float* q, const uint16_t* k_ctx, const uint16_t* v_ctx, const float* k_self,
                   const float* v_self, float* out, int64_t n_past, int n_block, int swa_window, int n_head, int n_kv,
                   int head_dim, float scale, void* stream) {
    if (n_block <= 0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0) return;
    if (head_dim > 256 || n_head % n_kv) throw std::logic_error("inkling2 dflash_attend: bad shape");
    dflash_attend_kernel<<<(unsigned) (n_block * n_head), 32u, 0, cs(stream)>>>(
        q, k_ctx, v_ctx, k_self, v_self, out, (long long) n_past, n_block, swa_window, n_head, n_kv, head_dim, scale);
    check("dflash_attend");
}

void dspark_pack_z(const float* state, const uint16_t* w1_bf16, int32_t prev, const float* h_out, const float* ctx,
                   float* z, int rank, int n_embd, void* stream) {
    const int total = 2 * rank + 2 * n_embd;
    if (total <= 0) return;
    dspark_pack_kernel<<<blocks_for((size_t) total, 256), 256, 0, cs(stream)>>>(state, w1_bf16, prev, h_out, ctx, z, rank,
                                                                                n_embd);
    check("dspark_pack_z");
}

void dspark_rnn_step(float* state, const float* proj, const float* bias, float* out_vec, int rank, void* stream) {
    if (rank <= 0) return;
    dspark_rnn_kernel<<<blocks_for((size_t) rank, 256), 256, 0, cs(stream)>>>(state, proj, bias, out_vec, rank);
    check("dspark_rnn_step");
}

void dspark_add_bias(float* logits, const float* delta, const float* bias, int n, void* stream) {
    if (n <= 0) return;
    dspark_bias_kernel<<<blocks_for((size_t) n, 256), 256, 0, cs(stream)>>>(logits, delta, bias, n);
    check("dspark_add_bias");
}

}  // namespace strata::poly::ink
