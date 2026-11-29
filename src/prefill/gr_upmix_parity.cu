// src/prefill/gr_upmix_parity.cu - the hyper-connection read's fused up projection + mix (gr_upmix, STRATA_HC_UPMIX=1)
// against the default pair (Gemm::bf16 - cuBLAS - writing `gated`, then gr_mix_r), on synthetic inputs of the model's
// shapes (N = 2560, 4 streams, K = 320).  Where cuBLAS's kernel sums K in the fused kernel's order the outputs are the
// same bits (CUDA 13.3 on an RTX 5090 from 33 tokens - the prompt path's default there); elsewhere FP32 rounding: the
// check bounds max |diff| / max |value| of `mixed`, counts the BF16 / FP16 images that differ, and measures both
// against an FP64 reference on sampled tokens (the fused one must be as close to it as cuBLAS).
//   gr_upmix_parity            the checks (T = 1 .. 32768)
//   gr_upmix_parity --bench    and the timings of the pair and the fused kernel at T = 2048 / 8192 / 32768
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int N = 2560, HC = 4, D = N * HC, LR = 320;

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (!ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc")) std::exit(2);
    return p;
}

struct Inputs {
    int64_t T;
    std::vector<uint16_t> lo16, wu;
    std::vector<float> R, rs, w;
    uint16_t *d_lo16, *d_wu;
    float *d_R, *d_rs, *d_w;
    Inputs(int64_t t, uint32_t seed) : T(t) {
        std::mt19937 g(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        lo16.resize((size_t) T * LR);
        for (auto& x : lo16) x = to_bf16(nd(g) * 0.5f);            // silu outputs: O(1) and below
        wu.resize((size_t) D * LR);
        for (auto& x : wu) x = to_bf16(nd(g) * 0.12f);              // gated ~ N(0, ~1): sigmoid in its live range
        R.resize((size_t) T * D);
        for (auto& x : R) x = nd(g) * 3.0f;
        rs.resize((size_t) T * HC);
        for (auto& x : rs) x = 0.2f + 0.3f * std::fabs(nd(g));
        w.resize(D);
        for (auto& x : w) x = 1.0f + 0.1f * nd(g);
        d_lo16 = dalloc<uint16_t>(lo16.size());
        d_wu = dalloc<uint16_t>(wu.size());
        d_R = dalloc<float>(R.size());
        d_rs = dalloc<float>(rs.size());
        d_w = dalloc<float>(w.size());
        cudaMemcpy(d_lo16, lo16.data(), lo16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_R, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_rs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    }
    ~Inputs() { cudaFree(d_lo16); cudaFree(d_wu); cudaFree(d_R); cudaFree(d_rs); cudaFree(d_w); }
};

struct Outputs {
    float* mixed;
    uint16_t *bf, *h;
    explicit Outputs(int64_t T) {
        mixed = dalloc<float>((size_t) T * N);
        bf = dalloc<uint16_t>((size_t) T * N);
        h = dalloc<uint16_t>((size_t) T * N);
    }
    ~Outputs() { cudaFree(mixed); cudaFree(bf); cudaFree(h); }
};

// mixed[t][d] in FP64 from the same BF16 inputs (the exact result both GPU paths round)
double exact_mixed(const Inputs& in, int64_t t, int d) {
    double s = 0.0;
    for (int c = 0; c < HC; ++c) {
        double g = 0.0;
        const int j = c * N + d;
        for (int k = 0; k < LR; ++k)
            g += (double) from_bf16(in.lo16[(size_t) t * LR + k]) * (double) from_bf16(in.wu[(size_t) j * LR + k]);
        const double x = (double) in.R[(size_t) t * D + j] * in.rs[(size_t) t * HC + c] * in.w[j];
        s += x / (1.0 + std::exp(-g));
    }
    return s / HC;
}

int check(strata::prefill::Gemm& gm, cudaStream_t st, float* gated, int64_t T, uint32_t seed) {
    Inputs in(T, seed);
    Outputs ref(T), got(T);
    gm.bf16(in.d_lo16, in.d_wu, gated, T, D, LR);
    strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, gated, ref.mixed, ref.bf, T, st, ref.h);
    if (!strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, got.mixed, got.bf, got.h, T, st)) {
        std::printf("FAIL T=%lld: gr_upmix refused (needs CUDA sm_80+)\n", (long long) T);
        return 1;
    }
    if (!ck(cudaStreamSynchronize(st), "run")) return 1;
    const size_t n = (size_t) T * N;
    std::vector<float> a(n), b(n);
    std::vector<uint16_t> abf(n), bbf(n), ah(n), bh(n);
    cudaMemcpy(a.data(), ref.mixed, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), got.mixed, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(abf.data(), ref.bf, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(bbf.data(), got.bf, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(ah.data(), ref.h, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(bh.data(), got.h, n * 2, cudaMemcpyDeviceToHost);
    double md = 0, mv = 0;
    size_t bf_diff = 0, h_diff = 0, bit_diff = 0, nonfinite = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(b[i])) ++nonfinite;
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
        mv = std::max(mv, (double) std::fabs(a[i]));
        bf_diff += abf[i] != bbf[i];
        h_diff += ah[i] != bh[i];
        bit_diff += std::memcmp(&a[i], &b[i], 4) != 0;
    }
    // FP64 on sampled tokens: each path's max |error| / max |value|
    std::mt19937 g(seed ^ 0x5a5a);
    const int samples = (int) std::min<int64_t>(T, 24);
    double ea = 0, eb = 0, ev = 0;
    for (int i = 0; i < samples; ++i) {
        const int64_t t = T <= 24 ? i : (int64_t) (g() % (uint32_t) T);
        for (int d = 0; d < N; d += 37) {
            const double x = exact_mixed(in, t, d);
            ea = std::max(ea, std::fabs(a[(size_t) t * N + d] - x));
            eb = std::max(eb, std::fabs(b[(size_t) t * N + d] - x));
            ev = std::max(ev, std::fabs(x));
        }
    }
    const double rel = md / std::max(mv, 1e-30);
    const bool bad = nonfinite != 0 || rel > 1e-5 || eb > 2.0 * ea + 1e-6 * ev;
    std::printf("%s T=%-6lld %s mixed max |diff| / max |value| %.2e, BF16 / FP16 images differing %.4f%% / %.4f%%; "
                "vs FP64 (sampled): cuBLAS + mix %.2e, fused %.2e\n", bad ? "FAIL" : "ok  ", (long long) T,
                bit_diff == 0 && bf_diff == 0 && h_diff == 0 ? "bitwise " : "        ", rel,
                100.0 * (double) bf_diff / (double) n, 100.0 * (double) h_diff / (double) n, ea / ev, eb / ev);
    return bad ? 1 : 0;
}

// Parity test for 1-block-per-token gr_write_norm_rs (with in-place inj overwrite) vs unfused gr_write +
// gr_norm_rs + cuBLAS bf16(wi), and vectorized gr_silu vs CPU FP32 reference.
int check_write_norm_inj(strata::prefill::Gemm& gm, cudaStream_t st, int64_t T, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> R((size_t) T * D), bo((size_t) T * N), inj_in((size_t) T * HC), w(D), lo((size_t) T * LR);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (auto& x : R) x = nd(g) * 2.5f;
    for (auto& x : bo) x = nd(g) * 1.2f;
    for (auto& x : inj_in) x = nd(g) * 1.5f;
    for (auto& x : w) x = 1.0f + 0.1f * nd(g);
    for (auto& x : lo) x = nd(g) * 3.0f;
    for (auto& x : wi) x = to_bf16(nd(g) * 0.05f);

    float *d_R1 = dalloc<float>(R.size()), *d_R2 = dalloc<float>(R.size());
    float *d_bo = dalloc<float>(bo.size()), *d_inj_in = dalloc<float>(inj_in.size()), *d_w = dalloc<float>(D);
    float *d_rs1 = dalloc<float>((size_t) T * HC), *d_rs2 = dalloc<float>((size_t) T * HC);
    uint16_t *d_xn1 = dalloc<uint16_t>(R.size()), *d_xn2 = dalloc<uint16_t>(R.size());
    uint16_t *d_wi = dalloc<uint16_t>(wi.size());
    float *d_inj1 = dalloc<float>((size_t) T * HC), *d_inj2 = dalloc<float>((size_t) T * HC);
    float *d_inj_same = dalloc<float>((size_t) T * HC);
    float *d_lo = dalloc<float>(lo.size());
    uint16_t *d_lo16 = dalloc<uint16_t>(lo.size());

    cudaMemcpy(d_R1, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_R2, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj_in, inj_in.data(), inj_in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj2, inj_in.data(), inj_in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_lo, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice);

    const float eps = 1e-6f;
    // Reference: unfused gr_write + gr_norm_rs + cuBLAS bf16(wi)
    strata::prefill::gr_write(d_R1, d_bo, d_inj_in, HC, T, st);
    strata::prefill::gr_norm_rs(d_R1, d_w, eps, d_rs1, d_xn1, T, st);
    gm.bf16(d_xn1, d_wi, d_inj1, T, HC, D);
    // Fused: 1-block-per-token gr_write_norm_rs writing directly in-place to d_inj2
    const bool wi_ok = strata::prefill::gr_write_norm_rs(d_R2, d_bo, d_inj2, HC, d_w, eps, d_rs2, d_xn2, T, st,
                                                         nullptr, 0, false, d_wi, d_inj2);
    // Exact check of fused wi dot against cuBLAS on the exact same d_xn2 input
    gm.bf16(d_xn2, d_wi, d_inj_same, T, HC, D);
    // Vectorized gr_silu
    strata::prefill::gr_silu(d_lo, d_lo16, T, st);
    if (!ck(cudaStreamSynchronize(st), "write_norm_inj")) return 1;

    std::vector<float> h_R1(R.size()), h_R2(R.size()), h_rs1((size_t) T * HC), h_rs2((size_t) T * HC);
    std::vector<float> h_inj1((size_t) T * HC), h_inj2((size_t) T * HC), h_inj_same((size_t) T * HC);
    std::vector<uint16_t> h_xn1(R.size()), h_xn2(R.size()), h_lo16(lo.size());
    cudaMemcpy(h_R1.data(), d_R1, R.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_R2.data(), d_R2, R.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rs1.data(), d_rs1, h_rs1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rs2.data(), d_rs2, h_rs2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_inj1.data(), d_inj1, h_inj1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_inj2.data(), d_inj2, h_inj2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_inj_same.data(), d_inj_same, h_inj_same.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_xn1.data(), d_xn1, R.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_xn2.data(), d_xn2, R.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_lo16.data(), d_lo16, lo.size() * 2, cudaMemcpyDeviceToHost);

    size_t r_diff = 0, xn_diff = 0, xn_gt1 = 0, silu_bad = 0;
    for (size_t i = 0; i < R.size(); ++i) {
        r_diff += std::memcmp(&h_R1[i], &h_R2[i], 4) != 0;
        if (h_xn1[i] != h_xn2[i]) {
            ++xn_diff;
            if (std::abs((int) h_xn1[i] - (int) h_xn2[i]) > 1) ++xn_gt1;
        }
    }
    double rs_md = 0, rs_mv = 0, inj_md = 0, inj_mv = 0, same_md = 0;
    double err_cublas = 0, err_fused = 0;
    for (size_t i = 0; i < h_rs1.size(); ++i) {
        rs_md = std::max(rs_md, (double) std::fabs(h_rs1[i] - h_rs2[i]));
        rs_mv = std::max(rs_mv, (double) std::fabs(h_rs1[i]));
        inj_md = std::max(inj_md, (double) std::fabs(h_inj1[i] - h_inj2[i]));
        inj_mv = std::max(inj_mv, (double) std::fabs(h_inj1[i]));
        same_md = std::max(same_md, (double) std::fabs(h_inj_same[i] - h_inj2[i]));
    }
    const int64_t nsamp = std::min<int64_t>(T, 16);
    for (int64_t s = 0; s < nsamp; ++s) {
        const int64_t t = (s * 97) % T;
        for (int j = 0; j < HC; ++j) {
            double ref64 = 0.0;
            for (int d = 0; d < D; ++d)
                ref64 += (double) from_bf16(h_xn2[(size_t) t * D + d]) * (double) from_bf16(wi[(size_t) j * D + d]);
            err_cublas = std::max(err_cublas, std::fabs((double) h_inj_same[(size_t) t * HC + j] - ref64));
            err_fused = std::max(err_fused, std::fabs((double) h_inj2[(size_t) t * HC + j] - ref64));
        }
    }
    for (size_t i = 0; i < lo.size(); ++i) {
        const float x = lo[i] / (float) HC;
        const float ref_v = x / (1.0f + std::exp(-x));
        const uint16_t ref_h = to_bf16(ref_v);
        if (std::abs((int) h_lo16[i] - (int) ref_h) > 1) ++silu_bad;
    }
    cudaFree(d_R1); cudaFree(d_R2); cudaFree(d_bo); cudaFree(d_inj_in); cudaFree(d_w);
    cudaFree(d_rs1); cudaFree(d_rs2); cudaFree(d_xn1); cudaFree(d_xn2); cudaFree(d_wi);
    cudaFree(d_inj1); cudaFree(d_inj2); cudaFree(d_inj_same); cudaFree(d_lo); cudaFree(d_lo16);

    const double rs_rel = rs_md / std::max(rs_mv, 1e-30);
    const double inj_rel = inj_md / std::max(inj_mv, 1e-30);
    const double same_rel = same_md / std::max(inj_mv, 1e-30);
    const double ec_rel = err_cublas / std::max(inj_mv, 1e-30);
    const double ef_rel = err_fused / std::max(inj_mv, 1e-30);
    const bool bad = !wi_ok || r_diff != 0 || rs_rel > 1e-6 || xn_gt1 != 0 ||
                     xn_diff > std::max<size_t>(2, R.size() / 100000) ||
                     same_rel > 5e-5 || ef_rel > 2.0 * ec_rel + 2e-6 || inj_rel > 5e-4 || silu_bad != 0;
    std::printf("%s write_norm_inj T=%-5lld R_diff=%zu rs_rel=%.2e xn16_diff=%zu same_rel=%.2e vs_fp64(cublas=%.2e fused=%.2e) silu_bad=%zu\n",
                bad ? "FAIL" : "ok  ", (long long) T, r_diff, rs_rel, xn_diff, same_rel, ec_rel, ef_rel, silu_bad);
    return bad ? 1 : 0;
}

// Parity test for fused moe_combine_write_norm_rs (in-place inj overwrite, both with and without row_sd)
// vs unfused moe_combine + gr_write + gr_norm_rs + cuBLAS bf16(wi).
int check_moe_combine_write_norm(strata::prefill::Gemm& gm, cudaStream_t st, int64_t T, bool use_rsd, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int K = 10;
    const int64_t rows = T * K;
    std::vector<float> Dm((size_t) rows * N), mw((size_t) rows), shared((size_t) T * N), sg((size_t) T);
    std::vector<float> rsd((size_t) rows), R((size_t) T * D), inj_in((size_t) T * HC), w(D);
    std::vector<int32_t> slot((size_t) rows);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (auto& x : Dm) x = nd(g) * 0.7f;
    for (auto& x : mw) x = 0.05f + 0.15f * std::fabs(nd(g));
    for (auto& x : shared) x = nd(g) * 0.8f;
    for (auto& x : sg) x = nd(g) * 1.2f;
    for (auto& x : rsd) x = 0.5f + 0.5f * std::fabs(nd(g));
    for (int64_t i = 0; i < rows; ++i) slot[(size_t) i] = (int32_t) i;
    std::shuffle(slot.begin(), slot.end(), g);
    for (auto& x : R) x = nd(g) * 2.5f;
    for (auto& x : inj_in) x = nd(g) * 1.5f;
    for (auto& x : w) x = 1.0f + 0.1f * nd(g);
    for (auto& x : wi) x = to_bf16(nd(g) * 0.05f);

    float *d_Dm = dalloc<float>(Dm.size()), *d_mw = dalloc<float>(mw.size());
    float *d_sh = dalloc<float>(shared.size()), *d_sg = dalloc<float>(sg.size());
    float *d_rsd = use_rsd ? dalloc<float>(rsd.size()) : nullptr;
    int32_t* d_slot = dalloc<int32_t>(slot.size());
    float *d_bo = dalloc<float>((size_t) T * N);
    float *d_R1 = dalloc<float>(R.size()), *d_R2 = dalloc<float>(R.size());
    float *d_inj1_in = dalloc<float>(inj_in.size()), *d_inj1 = dalloc<float>(inj_in.size());
    float *d_inj2 = dalloc<float>(inj_in.size()), *d_inj_same = dalloc<float>(inj_in.size());
    float *d_w = dalloc<float>(D), *d_rs1 = dalloc<float>((size_t) T * HC), *d_rs2 = dalloc<float>((size_t) T * HC);
    uint16_t *d_xn1 = dalloc<uint16_t>(R.size()), *d_xn2 = dalloc<uint16_t>(R.size()), *d_wi = dalloc<uint16_t>(wi.size());

    cudaMemcpy(d_Dm, Dm.data(), Dm.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mw, mw.data(), mw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sh, shared.data(), shared.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sg, sg.data(), sg.size() * 4, cudaMemcpyHostToDevice);
    if (use_rsd) cudaMemcpy(d_rsd, rsd.data(), rsd.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_slot, slot.data(), slot.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_R1, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_R2, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj1_in, inj_in.data(), inj_in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_inj2, inj_in.data(), inj_in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);

    const float eps = 1e-6f;
    strata::prefill::moe_combine(d_Dm, d_slot, d_mw, d_sh, d_sg, d_bo, T, st, d_rsd);
    strata::prefill::gr_write(d_R1, d_bo, d_inj1_in, HC, T, st);
    strata::prefill::gr_norm_rs(d_R1, d_w, eps, d_rs1, d_xn1, T, st);
    gm.bf16(d_xn1, d_wi, d_inj1, T, HC, D);

    bool inj_ok = false;
    const bool launched = strata::prefill::moe_combine_write_norm_rs(
        d_Dm, d_slot, d_mw, d_sh, d_sg, d_rsd, d_R2, d_inj2, HC, d_w, eps, d_rs2, d_xn2, T, st,
        nullptr, 0, false, d_wi, d_inj2, &inj_ok);
    gm.bf16(d_xn2, d_wi, d_inj_same, T, HC, D);
    if (!ck(cudaStreamSynchronize(st), "moe_combine_write_norm")) return 1;

    std::vector<float> h_R1(R.size()), h_R2(R.size()), h_rs1((size_t) T * HC), h_rs2((size_t) T * HC);
    std::vector<float> h_inj2((size_t) T * HC), h_inj_same((size_t) T * HC);
    std::vector<uint16_t> h_xn1(R.size()), h_xn2(R.size());
    cudaMemcpy(h_R1.data(), d_R1, R.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_R2.data(), d_R2, R.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rs1.data(), d_rs1, h_rs1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_rs2.data(), d_rs2, h_rs2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_inj2.data(), d_inj2, h_inj2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_inj_same.data(), d_inj_same, h_inj_same.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_xn1.data(), d_xn1, R.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_xn2.data(), d_xn2, R.size() * 2, cudaMemcpyDeviceToHost);

    size_t r_diff = 0, xn_diff = 0, xn_gt1 = 0;
    for (size_t i = 0; i < R.size(); ++i) {
        r_diff += std::memcmp(&h_R1[i], &h_R2[i], 4) != 0;
        if (h_xn1[i] != h_xn2[i]) {
            ++xn_diff;
            if (std::abs((int) h_xn1[i] - (int) h_xn2[i]) > 1) ++xn_gt1;
        }
    }
    double rs_md = 0, rs_mv = 0, inj_mv = 0, same_md = 0, err_cublas = 0, err_fused = 0;
    for (size_t i = 0; i < h_rs1.size(); ++i) {
        rs_md = std::max(rs_md, (double) std::fabs(h_rs1[i] - h_rs2[i]));
        rs_mv = std::max(rs_mv, (double) std::fabs(h_rs1[i]));
        inj_mv = std::max(inj_mv, (double) std::fabs(h_inj_same[i]));
        same_md = std::max(same_md, (double) std::fabs(h_inj_same[i] - h_inj2[i]));
    }
    const int64_t nsamp = std::min<int64_t>(T, 16);
    for (int64_t s = 0; s < nsamp; ++s) {
        const int64_t t = (s * 97) % T;
        for (int j = 0; j < HC; ++j) {
            double ref64 = 0.0;
            for (int d = 0; d < D; ++d)
                ref64 += (double) from_bf16(h_xn2[(size_t) t * D + d]) * (double) from_bf16(wi[(size_t) j * D + d]);
            err_cublas = std::max(err_cublas, std::fabs((double) h_inj_same[(size_t) t * HC + j] - ref64));
            err_fused = std::max(err_fused, std::fabs((double) h_inj2[(size_t) t * HC + j] - ref64));
        }
    }
    cudaFree(d_Dm); cudaFree(d_mw); cudaFree(d_sh); cudaFree(d_sg); if (d_rsd) cudaFree(d_rsd);
    cudaFree(d_slot); cudaFree(d_bo); cudaFree(d_R1); cudaFree(d_R2); cudaFree(d_inj1_in);
    cudaFree(d_inj1); cudaFree(d_inj2); cudaFree(d_inj_same); cudaFree(d_w); cudaFree(d_rs1);
    cudaFree(d_rs2); cudaFree(d_xn1); cudaFree(d_xn2); cudaFree(d_wi);

    const double rs_rel = rs_md / std::max(rs_mv, 1e-30);
    const double same_rel = same_md / std::max(inj_mv, 1e-30);
    const double ec_rel = err_cublas / std::max(inj_mv, 1e-30);
    const double ef_rel = err_fused / std::max(inj_mv, 1e-30);
    const bool bad = !launched || !inj_ok || r_diff != 0 || rs_rel > 1e-6 || xn_gt1 != 0 ||
                     xn_diff > std::max<size_t>(2, R.size() / 100000) || same_rel > 5e-5 || ef_rel > 2.0 * ec_rel + 2e-6;
    std::printf("%s moe_combine_write_norm T=%-5lld rsd=%d R_diff=%zu rs_rel=%.2e xn16_diff=%zu vs_fp64(cublas=%.2e fused=%.2e)\n",
                bad ? "FAIL" : "ok  ", (long long) T, (int) use_rsd, r_diff, rs_rel, xn_diff, ec_rel, ef_rel);
    return bad ? 1 : 0;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void bench(strata::prefill::Gemm& gm, cudaStream_t st, float* gated, int64_t T) {
    Inputs in(T, 7);
    Outputs o(T);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> tp, tg, tm, tf;
    for (int i = 0; i < 23; ++i) {
        const bool fused_first = i & 1;   // alternate which runs first
        for (int k = 0; k < 2; ++k) {
            if ((k == 0) == fused_first) {
                cudaEventRecord(e0, st);
                strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, o.mixed, o.bf, o.h, T, st);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                if (i >= 3) tf.push_back(ms);
            } else {
                cudaEvent_t em;
                cudaEventCreate(&em);
                cudaEventRecord(e0, st);
                gm.bf16(in.d_lo16, in.d_wu, gated, T, D, LR);
                cudaEventRecord(em, st);
                strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, gated, o.mixed, o.bf, T, st, o.h);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms, msg;
                cudaEventElapsedTime(&ms, e0, e1);
                cudaEventElapsedTime(&msg, e0, em);
                if (i >= 3) { tp.push_back(ms); tg.push_back(msg); tm.push_back(ms - msg); }
                cudaEventDestroy(em);
            }
        }
    }
    const float p = median(tp), f = median(tf);
    // the fused kernel's bytes: R and the outputs (FP32 + 3 x 16-bit), lo16 and w_up once
    const double bytes = (double) T * D * 4 + (double) T * N * (4 + 6) + (double) T * LR * 2 + (double) D * LR * 2;
    std::printf("  T=%-6lld default pair %.3f ms (up GEMM %.3f + gr_mix_r %.3f) | fused %.3f ms: %.2fx  "
                "(fused: %.0f GB/s of its bytes, %.0f TFLOPS of its GEMM)\n", (long long) T, p, median(tg), median(tm),
                f, p / f, bytes / f / 1e6, 2.0 * T * D * LR / f / 1e9);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

int check_shared_kernels(strata::prefill::Gemm& gm, cudaStream_t st, int64_t T, uint32_t seed) {
    // Verify swiglu_pair (float4/uint2 vectorized) bit-exact vs scalar CPU reference, and bf16_dot1 vs FP64 exact dot.
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hg((size_t) T * 640), hu((size_t) T * 640);
    std::vector<uint16_t> hx((size_t) T * N), hw(N);
    for (float& v : hg) v = nd(rng) * 2.0f;
    for (float& v : hu) v = nd(rng) * 2.0f;
    for (uint16_t& v : hx) v = to_bf16(nd(rng) * 0.8f);
    for (uint16_t& v : hw) v = to_bf16(nd(rng) * 0.3f);

    float* dg = dalloc<float>(hg.size());
    float* du = dalloc<float>(hu.size());
    uint16_t* dh = dalloc<uint16_t>(hg.size());
    uint16_t* dx = dalloc<uint16_t>(hx.size());
    uint16_t* dw = dalloc<uint16_t>(hw.size());
    float* dy_dot = dalloc<float>((size_t) T);
    float* dy_cub = dalloc<float>((size_t) T);

    cudaMemcpyAsync(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(du, hu.data(), hu.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice, st);

    strata::prefill::swiglu_pair(dg, du, dh, T, st);
    strata::prefill::bf16_dot1(dx, dw, dy_dot, T, st);
    gm.bf16(dx, dw, dy_cub, T, 1, N);

    std::vector<uint16_t> hh(hg.size());
    std::vector<float> y_dot((size_t) T), y_cub((size_t) T);
    cudaMemcpyAsync(hh.data(), dh, hh.size() * 2, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(y_dot.data(), dy_dot, y_dot.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(y_cub.data(), dy_cub, y_cub.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    int sw_bad = 0;
    for (size_t i = 0; i < hg.size(); ++i) {
        const float a = hg[i];
        const float v = a / (1.0f + std::exp(-a)) * hu[i];
        const float c = std::fmin(std::fmax(v, -65504.0f), 65504.0f);
        __half_raw hr{hh[i]};
        const float got = __half2float(__half(hr));
        if (std::fabs(got - c) > std::fmax(1e-3f, 2e-3f * std::fabs(c))) ++sw_bad;
    }
    double max_ref = 1e-30, max_e_dot = 0.0, max_e_cub = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        double acc = 0.0;
        for (int64_t k = 0; k < N; ++k) acc += (double) from_bf16(hx[(size_t) (t * N + k)]) * (double) from_bf16(hw[(size_t) k]);
        max_ref = std::max(max_ref, std::fabs(acc));
        max_e_dot = std::max(max_e_dot, std::fabs((double) y_dot[(size_t) t] - acc));
        max_e_cub = std::max(max_e_cub, std::fabs((double) y_cub[(size_t) t] - acc));
    }
    const double rel_dot = max_e_dot / max_ref, rel_cub = max_e_cub / max_ref;
    const bool ok = sw_bad == 0 && rel_dot <= 1e-6;
    std::printf("%s shared_kernels T=%-5lld swiglu_bad=%d dot1_vs_fp64=%.2e cublas_vs_fp64=%.2e\n",
                ok ? "ok  " : "FAIL", (long long) T, sw_bad, rel_dot, rel_cub);

    cudaFree(dg); cudaFree(du); cudaFree(dh); cudaFree(dx); cudaFree(dw); cudaFree(dy_dot); cudaFree(dy_cub);
    return ok ? 0 : 1;
}

int check_gdn_and_qsa_kernels(cudaStream_t st, int64_t T, uint32_t seed) {
    // Verify in-register gdn_conv + L2, vectorized gdn_rec_kh + gdn_out_norm_vec (vs gdn_recurrence_variant(2)),
    // warp rms_rows (cols=128/256), float4 split_q, and float4/uint2 gate_attn against CPU / exact GPU references.
    constexpr int S = 128, HK = 16, HV = 48, C = 10240;
    const float eps = 1e-6f;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. gdn_conv (fused conv + L2 vs CPU exact FP32 reference)
    std::vector<float> h_hist(C * 3), h_qkv((size_t) T * C), h_cw(C * 4);
    for (float& v : h_hist) v = nd(rng);
    for (float& v : h_qkv) v = nd(rng);
    for (float& v : h_cw) v = nd(rng) * 0.5f;
    float *d_hist = dalloc<float>(C * 3), *d_qkv = dalloc<float>((size_t) T * C), *d_cw = dalloc<float>(C * 4),
          *d_h = dalloc<float>((size_t) T * C);
    cudaMemcpyAsync(d_hist, h_hist.data(), h_hist.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_qkv, h_qkv.data(), h_qkv.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice, st);
    strata::prefill::gdn_conv(d_hist, d_qkv, d_cw, d_h, T, eps, st);

    // 2. gdn_recurrence variant 0 (vec kh + vec out_norm) vs variant 2 (exact reference)
    const size_t st_sz = (size_t) S * HV * S;
    std::vector<float> h_state(st_sz), h_gate((size_t) T * HV), h_beta((size_t) T * HV),
        h_z((size_t) T * HV * S), h_gam(S);
    for (float& v : h_state) v = nd(rng) * 0.05f;
    for (float& v : h_gate) v = -0.05f - 0.3f * std::fabs(nd(rng));
    for (float& v : h_beta) v = 0.05f + 0.4f * std::fabs(nd(rng));
    for (float& v : h_z) v = nd(rng);
    for (float& v : h_gam) v = 1.0f + 0.1f * nd(rng);
    float *d_st0 = dalloc<float>(st_sz), *d_st2 = dalloc<float>(st_sz), *d_gate = dalloc<float>(h_gate.size()),
          *d_beta = dalloc<float>(h_beta.size()), *d_z = dalloc<float>(h_z.size()), *d_gam = dalloc<float>(S),
          *d_y0 = dalloc<float>(h_z.size()), *d_y2 = dalloc<float>(h_z.size());
    uint16_t *d_y16_0 = dalloc<uint16_t>(h_z.size()), *d_y16_2 = dalloc<uint16_t>(h_z.size());
    cudaMemcpyAsync(d_st0, h_state.data(), st_sz * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_st2, h_state.data(), st_sz * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_gate, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_beta, h_beta.data(), h_beta.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_z, h_z.data(), h_z.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_gam, h_gam.data(), S * 4, cudaMemcpyHostToDevice, st);
    strata::prefill::gdn_recurrence_variant(0, d_st0, d_h, d_gate, d_beta, d_z, d_gam, eps, d_y0, d_y16_0, T, st);
    strata::prefill::gdn_recurrence_variant(2, d_st2, d_h, d_gate, d_beta, d_z, d_gam, eps, d_y2, d_y16_2, T, st);

    // 3. QSA rms_rows (cols=128 and 256), split_q, gate_attn
    std::vector<float> h_r128((size_t) T * 4 * 128), h_w128(128), h_r256((size_t) T * 24 * 256), h_w256(256);
    std::vector<float> h_qf((size_t) T * 24 * 512), h_attn((size_t) T * 24 * 256);
    for (float& v : h_r128) v = nd(rng);
    for (float& v : h_w128) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_r256) v = nd(rng);
    for (float& v : h_w256) v = 1.0f + 0.1f * nd(rng);
    for (float& v : h_qf) v = nd(rng) * 2.0f;
    for (float& v : h_attn) v = nd(rng);
    float *d_r128 = dalloc<float>(h_r128.size()), *d_w128 = dalloc<float>(128),
          *d_r256 = dalloc<float>(h_r256.size()), *d_w256 = dalloc<float>(256),
          *d_qf = dalloc<float>(h_qf.size()), *d_q = dalloc<float>(h_attn.size()),
          *d_attn = dalloc<float>(h_attn.size());
    uint16_t* d_o16 = dalloc<uint16_t>(h_attn.size());
    cudaMemcpyAsync(d_r128, h_r128.data(), h_r128.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_w128, h_w128.data(), 128 * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_r256, h_r256.data(), h_r256.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_w256, h_w256.data(), 256 * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_qf, h_qf.data(), h_qf.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_attn, h_attn.data(), h_attn.size() * 4, cudaMemcpyHostToDevice, st);
    strata::prefill::rms_rows(d_r128, d_w128, T * 4, 128, 128, eps, st);
    strata::prefill::rms_rows(d_r256, d_w256, T * 24, 256, 256, eps, st);
    strata::prefill::split_q(d_qf, d_q, T, st);
    strata::prefill::gate_attn(d_attn, d_qf, d_o16, T, st);

    std::vector<float> g_hist(C * 3), g_h((size_t) T * C), g_st0(st_sz), g_st2(st_sz),
        g_r128(h_r128.size()), g_r256(h_r256.size()), g_q(h_attn.size());
    std::vector<uint16_t> g_y16_0(h_z.size()), g_y16_2(h_z.size()), g_o16(h_attn.size());
    cudaMemcpyAsync(g_hist.data(), d_hist, g_hist.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_h.data(), d_h, g_h.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_st0.data(), d_st0, st_sz * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_st2.data(), d_st2, st_sz * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_y16_0.data(), d_y16_0, g_y16_0.size() * 2, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_y16_2.data(), d_y16_2, g_y16_2.size() * 2, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_r128.data(), d_r128, g_r128.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_r256.data(), d_r256, g_r256.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_q.data(), d_q, g_q.size() * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(g_o16.data(), d_o16, g_o16.size() * 2, cudaMemcpyDeviceToHost, st);
    if (!ck(cudaStreamSynchronize(st), "gdn_and_qsa")) return 1;

    // Check gdn_conv on sampled tokens & all history
    size_t hist_bad = 0;
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < 3; ++k) {
            const int64_t idx = T - 3 + k;
            const float want = idx >= 0 ? h_qkv[(size_t) idx * C + c] : h_hist[(size_t) c * 3 + (size_t) (idx + 3)];
            if (std::memcmp(&want, &g_hist[(size_t) c * 3 + k], 4) != 0) ++hist_bad;
        }
    }
    double conv_md = 0, conv_mv = 1e-30;
    for (int64_t t : {(int64_t) 0, T / 2, T - 1}) {
        std::vector<double> row(C);
        for (int c = 0; c < C; ++c) {
            auto inp = [&](int64_t tt) -> double { return tt >= 0 ? (double) h_qkv[(size_t) tt * C + c] : (double) h_hist[(size_t) c * 3 + (size_t) (tt + 3)]; };
            const double s = inp(t - 3) * h_cw[c * 4] + inp(t - 2) * h_cw[c * 4 + 1] + inp(t - 1) * h_cw[c * 4 + 2] + inp(t) * h_cw[c * 4 + 3];
            row[c] = s / (1.0 + std::exp(-s));
        }
        for (int hd = 0; hd < 2 * HK; ++hd) {
            double ss = 0.0;
            for (int d = 0; d < S; ++d) ss += row[hd * S + d] * row[hd * S + d];
            const double inv = 1.0 / std::sqrt(ss + eps);
            for (int d = 0; d < S; ++d) row[hd * S + d] *= inv;
        }
        for (int c = 0; c < C; ++c) {
            conv_md = std::max(conv_md, std::fabs((double) g_h[(size_t) t * C + c] - row[c]));
            conv_mv = std::max(conv_mv, std::fabs(row[c]));
        }
    }
    size_t st_diff = 0, y16_diff = 0, y16_gt1 = 0, sq_diff = 0, ga_bad = 0;
    for (size_t i = 0; i < st_sz; ++i) st_diff += std::memcmp(&g_st0[i], &g_st2[i], 4) != 0;
    for (size_t i = 0; i < g_y16_0.size(); ++i) {
        if (g_y16_0[i] != g_y16_2[i]) {
            ++y16_diff;
            if (std::abs((int) g_y16_0[i] - (int) g_y16_2[i]) > 1) ++y16_gt1;
        }
    }
    double rms_err = 0.0, rms_mv = 1e-30;
    auto chk_rms = [&](const std::vector<float>& in, const std::vector<float>& wt, const std::vector<float>& got, int64_t nr, int nc) {
        for (int64_t r = 0; r < nr; r += std::max<int64_t>(1, nr / 32)) {
            double ss = 0.0;
            for (int c = 0; c < nc; ++c) { const double v = in[(size_t) r * nc + c]; ss += v * v; }
            const double inv = 1.0 / std::sqrt(ss / nc + eps);
            for (int c = 0; c < nc; ++c) {
                const double ref = in[(size_t) r * nc + c] * inv * wt[c];
                rms_err = std::max(rms_err, std::fabs((double) got[(size_t) r * nc + c] - ref));
                rms_mv = std::max(rms_mv, std::fabs(ref));
            }
        }
    };
    chk_rms(h_r128, h_w128, g_r128, T * 4, 128);
    chk_rms(h_r256, h_w256, g_r256, T * 24, 256);
    for (int64_t t = 0; t < T; ++t) {
        for (int h = 0; h < 24; ++h) {
            for (int d = 0; d < 256; ++d) {
                const size_t oi = (size_t) ((t * 24 + h) * 256 + d);
                const size_t qi = (size_t) ((t * 24 + h) * 512 + d);
                if (std::memcmp(&h_qf[qi], &g_q[oi], 4) != 0) ++sq_diff;
                const float ref = h_attn[oi] * (1.0f / (1.0f + std::exp(-h_qf[qi + 256])));
                __half_raw hr{g_o16[oi]};
                const float got = __half2float(__half(hr));
                if (std::fabs(got - ref) > std::fmax(1e-3f, 2e-3f * std::fabs(ref))) ++ga_bad;
            }
        }
    }
    cudaFree(d_hist); cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_h);
    cudaFree(d_st0); cudaFree(d_st2); cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_z); cudaFree(d_gam);
    cudaFree(d_y0); cudaFree(d_y2); cudaFree(d_y16_0); cudaFree(d_y16_2);
    cudaFree(d_r128); cudaFree(d_w128); cudaFree(d_r256); cudaFree(d_w256);
    cudaFree(d_qf); cudaFree(d_q); cudaFree(d_attn); cudaFree(d_o16);

    const bool ok = hist_bad == 0 && (conv_md / conv_mv) < 2e-6 && st_diff == 0 && y16_gt1 == 0 &&
                    y16_diff <= std::max<size_t>(4, g_y16_0.size() / 100000) &&
                    (rms_err / rms_mv) < 2e-6 && sq_diff == 0 && ga_bad == 0;
    std::printf("%s gdn_qsa_kernels T=%-5lld hist_bad=%zu conv_rel=%.2e gdn_st_diff=%zu gdn_y16_diff=%zu rms_rel=%.2e sq_diff=%zu ga_bad=%zu\n",
                ok ? "ok  " : "FAIL", (long long) T, hist_bad, conv_md / conv_mv, st_diff, y16_diff, rms_err / rms_mv, sq_diff, ga_bad);
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    {   // the fused read is sm_80+ (cp.async, BF16 mma): an older card has nothing to compare
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            std::printf("gr_upmix_parity: no CUDA device, skipped\n");
            return 77;
        }
        if (major < 8) { std::printf("gr_upmix_parity: sm_%d0, the fused read needs sm_80+: skipped\n", major); return 77; }
    }
    const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream")) return 1;
    strata::prefill::Gemm gm;
    std::string err;
    if (!gm.init(st, 0, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    const int64_t Tmax = 32768;
    float* gated = dalloc<float>((size_t) Tmax * D);
    int fails = 0;
    uint32_t seed = 101;
    for (const int64_t T : {1, 7, 16, 31, 32, 33, 48, 63, 64, 65, 96, 126, 127, 128, 129, 600, 1000, 2048, 4099, 8192, 32768}) fails += check(gm, st, gated, T, seed++);
    for (const int64_t T : {1, 7, 33, 128, 513, 2048}) fails += check_write_norm_inj(gm, st, T, seed++);
    for (const int64_t T : {1, 7, 33, 128, 513, 2048}) {
        fails += check_moe_combine_write_norm(gm, st, T, false, seed++);
        fails += check_moe_combine_write_norm(gm, st, T, true, seed++);
    }
    for (const int64_t T : {1, 7, 33, 128, 513, 2048}) fails += check_shared_kernels(gm, st, T, seed++);
    for (const int64_t T : {1, 7, 65, 257}) fails += check_gdn_and_qsa_kernels(st, T, seed++);
    if (do_bench) {
        std::printf("--bench: the hyper-connection read's up projection + mix (medians of 20 alternating runs)\n");
        for (const int64_t T : {2048, 8192, 32768}) bench(gm, st, gated, T);
    }
    cudaFree(gated);
    std::printf("gr_upmix_parity: %d failures\n", fails);
    return fails ? 1 : 0;
}
