// src/poly/mmq.cu - see the header.  The kernels are compiled from the llama.cpp checkout the build already takes
// ggml from; src/prefill/ggml_cuda_host.cu supplies the host symbols of ggml-cuda.cu they use.
#include "mmq.hpp"

#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"

#ifdef STRATA_POLY_MMQ_TAB
#include "moe_mmq_tab.hpp"   // declarations: the instances are the per-type TUs CMake generates (poly_mmq_tab/)
#endif

#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

// The types with kernels in this build: one template instance each in CMakeLists.txt.  NVFP4 (Inkling 2's experts)
// on CUDA and HIP alike: llama.cpp's generic NVFP4 tile (dp4a, 16 values a scale) has configurations for every card
// family, RDNA2 (the Steam Deck) among them; on Blackwell fits() leaves it out (below).
#define STRATA_POLY_MMQ_TYPES(X)                                                                                \
    X(Q2_0) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K)                     \
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS) X(MXFP4) X(NVFP4)

// the types with pointer-table instances (CMakeLists.txt, _strata_poly_tab_types): the list above but Q2_0, MXFP4
// and NVFP4 (a Q2_0 table is not built here: STRATA_POLY_MMQ_TAB is off in every build we make, so it is untested)
#define STRATA_POLY_TAB_TYPES(X)                                                                                \
    X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(Q8_0) X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K)                             \
    X(IQ1_S) X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ3_XXS) X(IQ3_S) X(IQ4_NL) X(IQ4_XS)

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

// mul()'s and mul_tab()'s arguments to llama.cpp's launcher: the matrices are the channels of x; the tokens' rows
// are the columns of y and of dst
mmq_args args_of(const void* w, ggml_type t, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                 const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                 int64_t ld_dst) {
    mmq_args a = {};
    a.x = (const char*) w;
    a.type_x = t;
    a.y = (const int*) xq;
    a.ids_dst = ids;
    a.expert_bounds = bounds;
    a.dst = dst;
    a.ncols_x = w_cols;
    a.nrows_x = w_rows;
    a.stride_row_x = w_cols / ggml_blck_size(t);
    a.ncols_y = total_rows;
    a.ncols_dst = total_rows;
    a.nrows_dst = ld_dst;
    a.nchannels_x = n;
    a.nchannels_y = n;
    a.stride_channel_x = (int64_t) (stride / ggml_type_size(t));
    a.nsamples_x = 1;
    a.nsamples_y = 1;
    a.ncols_max = max_rows;
    a.ncols_opt = max_rows;
    return a;
}

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float mmq_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

__device__ __forceinline__ float mmq_swiglu_clamp(float g, float u, float limit) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    return g / (1.0f + expf(-g)) * u;
}

__device__ __forceinline__ float mmq_situ(float a, float b, float s, float beta, float linear_beta) {
    if (s != 1.0f) {
        a *= s;
        b *= s;
    }
    const float act = beta * tanhf(a / beta) / (1.0f + expf(-a));
    const float lin = linear_beta > 0.0f ? linear_beta * tanhf(b / linear_beta) : b;
    return act * lin;
}

__device__ __forceinline__ float mmq_relu_sqr_clamp(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    const float y = limit > 0.0f ? limit * tanhf(x * (1.0f / limit)) : x;
    return y * y;
}

template <mmq_q8_1_ds_layout ds_layout, int ACT>
__global__ void quantize_act_mmq_q8_1_kernel(
        const float* __restrict__ gu, void* __restrict__ vy,
        const int64_t cols, const int64_t ne0, const int ne1,
        const float p0, const float p1, const Mmq::SituGroups sg) {
    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;
    const int64_t i0 = ((int64_t) blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;

    const int row = (int) blockIdx.x;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < cols) {
        if constexpr (ACT == 3) {
            const float* ur = gu + (size_t) row * (size_t) cols + (size_t) i0;
            const float4 uv = *reinterpret_cast<const float4*>(ur);
            xi.x = mmq_relu_sqr_clamp(uv.x, p0);
            xi.y = mmq_relu_sqr_clamp(uv.y, p0);
            xi.z = mmq_relu_sqr_clamp(uv.z, p0);
            xi.w = mmq_relu_sqr_clamp(uv.w, p0);
        } else {
        const float* gr = gu + (size_t) row * (2 * (size_t) cols) + (size_t) i0;
        const float4 gv = *reinterpret_cast<const float4*>(gr);
        const float4 uv = *reinterpret_cast<const float4*>(gr + cols);
        if constexpr (ACT == 0) {
            xi.x = mmq_swiglu_clamp(gv.x, uv.x, p0);
            xi.y = mmq_swiglu_clamp(gv.y, uv.y, p0);
            xi.z = mmq_swiglu_clamp(gv.z, uv.z, p0);
            xi.w = mmq_swiglu_clamp(gv.w, uv.w, p0);
        } else if constexpr (ACT == 1) {
            xi.x = mmq_gelu(gv.x) * uv.x;
            xi.y = mmq_gelu(gv.y) * uv.y;
            xi.z = mmq_gelu(gv.z) * uv.z;
            xi.w = mmq_gelu(gv.w) * uv.w;
        } else {
            float s = 1.0f;
            if (sg.n == 1) {
                s = sg.scale[0];
            } else if (sg.n > 1) {
                int lo = 0, hi = sg.n - 1;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (row >= sg.start[mid + 1]) lo = mid + 1;
                    else hi = mid;
                }
                s = sg.scale[lo];
            }
            xi.x = mmq_situ(gv.x, uv.x, s, p0, p1);
            xi.y = mmq_situ(gv.y, uv.y, s, p0, p1);
            xi.z = mmq_situ(gv.z, uv.z, s, p0, p1);
            xi.w = mmq_situ(gv.w, uv.w, s, p0, p1);
        }
        }
    }

    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset, WARP_SIZE));
    }

    float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset, WARP_SIZE);
        }
    }

    const float d_inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q;
    q.x = (int8_t) roundf(xi.x * d_inv);
    q.y = (int8_t) roundf(xi.y * d_inv);
    q.z = (int8_t) roundf(xi.z * d_inv);
    q.w = (int8_t) roundf(xi.w * d_inv);
    const float d = amax > 0.0f ? (1.0f / d_inv) : 0.0f;

    block_q8_1_mmq* y = (block_q8_1_mmq*) vy;
    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs = i0 % QK8_1_MMQ;
    const int64_t ib = k_block * ne1 + blockIdx.x;
    char4* yqs4 = (char4*) y[ib].qs;
    yqs4[iqs / 4] = q;

    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y[ib].d2s6[2 + iqs / 16] = sum;
            if (iqs % 64 == 0) y[ib].d2s6[iqs / 64] = d;
        }
    } else if (iqs % 32 == 0) {
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            y[ib].ds4[iqs / 32] = make_half2(d, sum);
        } else {
            y[ib].d4[iqs / 32] = d;
        }
    }
}

template <int ACT>
bool launch_quantize_act(const float* gate_up, void* xq, int type, int64_t cols, int64_t rows,
                         float p0, float p1, const Mmq::SituGroups& sg, void* stream) {
    if (rows <= 0) return true;
    if (cols <= 0 || (cols & 3) != 0) return false;
    if constexpr (ACT == 2) {
        if (sg.n < 1 || sg.n > 128 || sg.start[0] != 0 || sg.start[sg.n] != (int) rows) return false;
    }
    const ggml_type t = (ggml_type) type;
    if (t == GGML_TYPE_MXFP4 && blackwell_mma_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc))
        return false;
    const int64_t ne0 = pad512(cols);
    const dim3 block_dims(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    const dim3 grid_dims((unsigned) rows, (unsigned) ((ne0 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ)), 1);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (mmq_get_q8_1_ds_layout(t)) {
    case MMQ_Q8_1_DS_LAYOUT_D4:
        quantize_act_mmq_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_D4, ACT><<<grid_dims, block_dims, 0, s>>>(
            gate_up, xq, cols, ne0, (int) rows, p0, p1, sg);
        break;
    case MMQ_Q8_1_DS_LAYOUT_DS4:
        quantize_act_mmq_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_DS4, ACT><<<grid_dims, block_dims, 0, s>>>(
            gate_up, xq, cols, ne0, (int) rows, p0, p1, sg);
        break;
    case MMQ_Q8_1_DS_LAYOUT_D2S6:
        quantize_act_mmq_q8_1_kernel<MMQ_Q8_1_DS_LAYOUT_D2S6, ACT><<<grid_dims, block_dims, 0, s>>>(
            gate_up, xq, cols, ne0, (int) rows, p0, p1, sg);
        break;
    default:
        return false;
    }
    ck("mmq quantize_act");
    return true;
}

}  // namespace

Mmq::Mmq() { ctx_ = new ggml_backend_cuda_context(ggml_cuda_get_device()); }

Mmq::~Mmq() { delete (ggml_backend_cuda_context*) ctx_; }

// mul_mat_q_case's own choice: a tile size whose configuration exists for this card and fits its shared memory.
// It aborts the process when there is none.
//
// The kernels step through a matrix MMQ_ITER_K columns at a time and read a whole step.  Where a row ends inside a
// step they read on into what lies behind it, and multiply that by the zeros quantize() pads the rows of x with.
// So what lies behind a matrix must be readable and must not be read as an infinite block scale: the engine keeps
// zero bytes there (kTail in runtime.hpp), as ggml-cuda does behind its tensors.
bool Mmq::fits(int type, int64_t w_rows, int64_t w_cols) {
    const ggml_type t = (ggml_type) type;
    switch (t) {
#define X(T) case GGML_TYPE_##T:
        STRATA_POLY_MMQ_TYPES(X)
#undef X
        break;
        default: return false;
    }
    if (w_cols % ggml_blck_size(t) != 0) return false;
    const bool fallback = w_rows % 128 != 0;
    const auto& dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    // MXFP4's instance is built for 12.0a on Blackwell (CMakeLists.txt): another Blackwell has no image of it
    if (t == GGML_TYPE_MXFP4 && dev.cc >= GGML_CUDA_CC_BLACKWELL && dev.cc != GGML_CUDA_CC_BLACKWELL) return false;
    // NVFP4 on Blackwell takes its rows as FP4 blocks with a scale buffer (ggml's mmq.cu), which mul() does not pass
    if (t == GGML_TYPE_NVFP4 && blackwell_mma_available(dev.cc)) return false;
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(t, J, fallback, dev.cc);
        if (c.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(c, dev.cc) <= dev.smpbo) return true;
    }
    return false;
}

// the kernels read whole tiles, so the last rows need room behind them
size_t Mmq::q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (pad512(cols) / QK8_1_MMQ) * sizeof(block_q8_1_mmq) + 128 * sizeof(block_q8_1_mmq);
}

bool Mmq::half_sums(int type) {
    const mmq_q8_1_ds_layout layout = mmq_get_q8_1_ds_layout((ggml_type) type);
    return layout == MMQ_Q8_1_DS_LAYOUT_DS4 || layout == MMQ_Q8_1_DS_LAYOUT_D2S6;
}

int Mmq::q8_layout(int type) {
    const ggml_type t = (ggml_type) type;
    if (t == GGML_TYPE_MXFP4 && blackwell_mma_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc))
        return 100;   // Blackwell native FP4 layout (distinct from Q8_1 layouts)
    return (int) mmq_get_q8_1_ds_layout(t);
}

// launch_mul_mat_q's choice for each tile width: with stream-k the blocks share the tiles' sums out by the number
// of tiles, and a fixup adds the parts
bool Mmq::split_exact(int type, int64_t w_rows) {
    const ggml_type t = (ggml_type) type;
    const bool fallback = w_rows % 128 != 0;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config c = ggml_cuda_mmq_get_config(t, J, fallback, cc);
        if (c.type != GGML_TYPE_COUNT && c.stream_k) return false;
    }
    return true;
}

void Mmq::quantize(const float* x, const int32_t* ids, void* xq, int type, int64_t cols, int64_t ld, int64_t rows,
                   void* stream) {
    if (rows <= 0) return;
    const ggml_type t = (ggml_type) type;
    // On Blackwell llama.cpp's MXFP4 tiles take the rows as FP4 blocks, half the bytes of Q8_1's (mmq.cu's
    // use_native_fp4); the rows of another type, or another card, are Q8_1.
    if (t == GGML_TYPE_MXFP4 && blackwell_mma_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        const bool aligned = (uintptr_t) x % 32 == 0 && ((size_t) ld * sizeof(float)) % 32 == 0;
        quantize_mmq_fp4_cuda(x, ids, xq, nullptr, t, aligned, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                              (cudaStream_t) stream);
    } else {
        quantize_mmq_q8_1_cuda(x, ids, xq, t, cols, ld, rows * ld, rows * ld, pad512(cols), rows, 1, 1,
                               (cudaStream_t) stream);
    }
    ck("mmq quantize");
}

bool Mmq::quantize_swiglu(const float* gate_up, void* xq, int type, int64_t cols, int64_t rows,
                          float limit, void* stream) {
    SituGroups sg{};
    return launch_quantize_act<0>(gate_up, xq, type, cols, rows, limit, 0.0f, sg, stream);
}

bool Mmq::quantize_geglu(const float* gate_up, void* xq, int type, int64_t cols, int64_t rows, void* stream) {
    SituGroups sg{};
    return launch_quantize_act<1>(gate_up, xq, type, cols, rows, 0.0f, 0.0f, sg, stream);
}

bool Mmq::quantize_situ(const float* gate_up, void* xq, int type, int64_t cols, int64_t rows,
                        const SituGroups& sg, float beta, float linear_beta, void* stream) {
    return launch_quantize_act<2>(gate_up, xq, type, cols, rows, beta, linear_beta, sg, stream);
}

bool Mmq::quantize_relu_sqr(const float* up, void* xq, int type, int64_t cols, int64_t rows,
                            float limit, void* stream) {
    SituGroups sg{};
    return launch_quantize_act<3>(up, xq, type, cols, rows, limit, 0.0f, sg, stream);
}

void Mmq::mul(const void* w, int type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
              const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
              int64_t ld_dst, void* stream) {
    if (n <= 0 || max_rows <= 0) return;
    const ggml_type t = (ggml_type) type;
    const mmq_args a = args_of(w, t, w_rows, w_cols, stride, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst);

    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    const cudaStream_t s = (cudaStream_t) stream;
    switch (t) {
#define X(T) case GGML_TYPE_##T: mul_mat_q_case<GGML_TYPE_##T>(ctx, a, s); break;
        STRATA_POLY_MMQ_TYPES(X)
#undef X
        default: throw std::runtime_error("mmq: tensor type " + std::to_string(type) + " is not built");
    }
    ck("mmq product");
}

bool Mmq::tab(int type) {
#ifdef STRATA_POLY_MMQ_TAB
    switch ((ggml_type) type) {
#define X(T) case GGML_TYPE_##T:
        STRATA_POLY_TAB_TYPES(X)
#undef X
        return true;
        default: return false;
    }
#else
    (void) type;
    return false;
#endif
}

bool Mmq::mul_tab(const void* const* w, int type, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                  const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                  int64_t ld_dst, void* stream) {
    if (n <= 0 || max_rows <= 0) return true;
    if (n > kTab) throw std::invalid_argument("mmq: " + std::to_string(n) + " matrices in one pointer-table launch");
#ifdef STRATA_POLY_MMQ_TAB
    const ggml_type t = (ggml_type) type;
    // the stride is not read: each channel's matrix starts where the table says
    const mmq_args a = args_of(w[0], t, w_rows, w_cols, 0, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst);
    strata::prefill::mmq::mmq_x_tab tab = {};
    for (int i = 0; i < n; ++i) tab.p[i] = (const char*) w[i];
    auto& ctx = *(ggml_backend_cuda_context*) ctx_;
    const cudaStream_t s = (cudaStream_t) stream;
    bool launched = false;
    switch (t) {
#define X(T)                                                                                                       \
    case GGML_TYPE_##T:                                                                                            \
        launched = strata::prefill::mmq::mul_mat_q_tab_case<GGML_TYPE_##T>(ctx, a, tab, s);                        \
        break;
        STRATA_POLY_TAB_TYPES(X)
#undef X
        default: return false;
    }
    ck("mmq product");
    return launched;
#else
    (void) w; (void) type; (void) w_rows; (void) w_cols; (void) xq; (void) bounds; (void) ids; (void) total_rows;
    (void) dst; (void) ld_dst; (void) stream;
    return false;
#endif
}

}  // namespace strata::poly
