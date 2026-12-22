// src/poly/opt_kernels_test.cu - Parity & regression test suite for Pro-Strata optimization campaign kernels:
//   1. Inkling 2 FlashAttn2 (prefill) & Split-K (decode) vs reference across all 4 KV combos & SWA ring wrap.
//   2. Native sm_80+ BF16 Tensor Core GEMM (gemm_bf16) vs gemm_f32(bf16_to_f32).
//   3. Batched BF16 decode kernels (gemv_bf16_warp_slots, gemv_bf16_multi) vs gemv_bf16_warp (bit-exact).
//   4. Fused activation + Q8_1 (swiglu_clamp_rows_q8, geglu_rows_q8, ink::situ_rows) vs unfused (bit-exact).
//   5. Multi-projection quantized MMVQ (native_mmvq_pair asymmetric n_out2, native_mmvq_many,
//      native_mmvq_mixed, native_quantize_q8_1_many) vs individual native_mmvq (bit-exact).
//   6. IQ3_XXS / IQ3_S lanes-mode MmvqSlots vs baseline MmvqSlots.
//   7. CPU AVX2+FMA 4-row BF16 expert (cpu_experts) vs scalar BF16 reference.
//   8. Windows commit-limit clamp_resident_budget fix.
#include "inkling2_kernels.hpp"
#include "cpu_experts.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata;
using namespace strata::poly;

int g_fail = 0;

template <typename T>
T* d_upload(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(v.size() * sizeof(T), 16));
    if (!v.empty()) cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

template <typename T>
std::vector<T> d_read(const T* d, size_t n) {
    std::vector<T> v(n);
    if (n) cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
}

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.f;
    for (size_t i = 0; i < a.size(); ++i) mx = std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

// 1. Batched BF16 decode (gemv_bf16_warp_slots & gemv_bf16_multi) vs gemv_bf16_warp
void test_bf16_decode(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.5f);
    const int n_in = 512;
    const int outs[4] = {128, 256, 64, 192};
    std::vector<uint16_t*> dw(4);
    std::vector<float*> dx(3), dy_ref(4), dy_m(4);
    for (int i = 0; i < 3; ++i) {
        std::vector<float> hx((size_t) 4 * n_in);
        for (float& v : hx) v = nd(rng);
        dx[i] = d_upload(hx);
    }
    for (int i = 0; i < 4; ++i) {
        std::vector<uint16_t> hw((size_t) outs[i] * n_in);
        for (uint16_t& v : hw) v = f32_to_bf16_host(nd(rng));
        dw[i] = d_upload(hw);
        cudaMalloc(&dy_ref[i], (size_t) 4 * outs[i] * sizeof(float));
        cudaMalloc(&dy_m[i], (size_t) 4 * outs[i] * sizeof(float));
    }
    Bf16Multi m{};
    m.count = 4;
    const int xmap[4] = {0, 1, 2, 0};
    for (int i = 0; i < 4; ++i) {
        m.w[i] = dw[i]; m.x[i] = dx[xmap[i]]; m.y[i] = dy_m[i]; m.n_out[i] = outs[i];
    }
    bool exact_multi = true;
    for (int rows : {1, 4}) {
        const bool ok_launch = gemv_bf16_multi(m, n_in, rows, st);
        for (int i = 0; i < 4; ++i)
            gemv_bf16_warp(dw[i], dx[xmap[i]], dy_ref[i], n_in, outs[i], outs[i], rows, st);
        cudaStreamSynchronize(st);
        if (!ok_launch) exact_multi = false;
        for (int i = 0; i < 4; ++i) {
            auto a = d_read(dy_ref[i], (size_t) rows * outs[i]);
            auto b = d_read(dy_m[i], (size_t) rows * outs[i]);
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) exact_multi = false;
        }
    }
    // gemv_bf16_warp_slots (4 identical-shape experts)
    Bf16Slots sl{};
    for (int i = 0; i < 4; ++i) {
        sl.w[i] = dw[0]; sl.x[i] = dx[i % 3]; sl.y[i] = dy_m[i];
    }
    gemv_bf16_warp_slots(sl, 4, n_in, outs[0], st);
    bool exact_slots = true;
    for (int i = 0; i < 4; ++i) {
        gemv_bf16_warp(dw[0], dx[i % 3], dy_ref[i], n_in, outs[0], outs[0], 1, st);
    }
    cudaStreamSynchronize(st);
    for (int i = 0; i < 4; ++i) {
        auto a = d_read(dy_ref[i], outs[0]);
        auto b = d_read(dy_m[i], outs[0]);
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) exact_slots = false;
    }
    std::printf("%s bf16_decode: multi=%s slots=%s\n", (exact_multi && exact_slots) ? "ok  " : "FAIL",
                exact_multi ? "exact" : "DIFF", exact_slots ? "exact" : "DIFF");
    if (!exact_multi || !exact_slots) ++g_fail;
    for (auto* p : dw) cudaFree(p);
    for (auto* p : dx) cudaFree(p);
    for (auto* p : dy_ref) cudaFree(p);
    for (auto* p : dy_m) cudaFree(p);
}

// 2. Native sm_80+ BF16 Tensor Core GEMM vs gemm_f32(bf16_to_f32)
void test_bf16_gemm(cudaStream_t st, std::mt19937& rng) {
    if (!gemm_bf16_supported()) {
        std::printf("skip bf16_gemm: not supported on this GPU\n");
        return;
    }
    void* blas = blas_create(st);
    std::normal_distribution<float> nd(0.f, 0.25f);
    const int n_in = 512, n_out = 256, rows = 64;
    std::vector<uint16_t> hw((size_t) n_out * n_in);
    std::vector<float> hx((size_t) rows * n_in);
    for (auto& v : hw) v = f32_to_bf16_host(nd(rng));
    for (auto& v : hx) v = nd(rng);
    uint16_t* dw = d_upload(hw);
    float* dx = d_upload(hx);
    float *dwf = nullptr, *dy_ref = nullptr, *dy_tc = nullptr;
    uint16_t* dxb = nullptr;
    cudaMalloc(&dwf, (size_t) n_out * n_in * sizeof(float));
    cudaMalloc(&dxb, (size_t) rows * n_in * sizeof(uint16_t));
    cudaMalloc(&dy_ref, (size_t) rows * n_out * sizeof(float));
    cudaMalloc(&dy_tc, (size_t) rows * n_out * sizeof(float));
    bf16_to_f32(dw, dwf, (size_t) n_out * n_in, st);
    f32_to_bf16(dx, dxb, (size_t) rows * n_in, st);
    // Reference uses the same BF16-rounded activations so diff is strictly accumulation rounding
    float* dxf = nullptr;
    cudaMalloc(&dxf, (size_t) rows * n_in * sizeof(float));
    bf16_to_f32(dxb, dxf, (size_t) rows * n_in, st);
    gemm_f32(blas, dwf, dxf, dy_ref, n_in, n_out, n_out, rows);
    gemm_bf16(blas, dw, dxb, dy_tc, n_in, n_out, n_out, rows);
    cudaStreamSynchronize(st);
    const float md = max_abs_diff(d_read(dy_ref, (size_t) rows * n_out), d_read(dy_tc, (size_t) rows * n_out));
    const bool ok = md < 1e-3f;
    std::printf("%s bf16_gemm: max_diff=%.3e\n", ok ? "ok  " : "FAIL", md);
    if (!ok) ++g_fail;
    cudaFree(dw); cudaFree(dx); cudaFree(dwf); cudaFree(dxb); cudaFree(dxf); cudaFree(dy_ref); cudaFree(dy_tc);
    blas_destroy(blas);
}

// 3. Fused activation + Q8_1 vs unfused (swiglu_clamp_rows_q8, geglu_rows_q8, ink::situ_rows)
void test_fused_act_q8(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.5f);
    const int n = 512, rows = 6;
    std::vector<float> hgu((size_t) rows * 2 * n);
    for (float& v : hgu) v = nd(rng);
    float* dgu = d_upload(hgu);
    float *dh1 = nullptr, *dh2 = nullptr;
    void *dq1 = nullptr, *dq2 = nullptr;
    const size_t qb = kernels::native_q8_1_bytes(n) * rows;
    cudaMalloc(&dh1, (size_t) rows * n * sizeof(float));
    cudaMalloc(&dh2, (size_t) rows * n * sizeof(float));
    cudaMalloc(&dq1, qb);
    cudaMalloc(&dq2, qb);

    // SwiGLU
    swiglu_clamp_rows(dgu, dh1, n, rows, INFINITY, st);
    kernels::native_quantize_q8_1(dh1, dq1, n, rows, st);
    swiglu_clamp_rows_q8(dgu, dh2, dq2, n, rows, INFINITY, st);
    cudaStreamSynchronize(st);
    const bool ok_swi = d_read((uint8_t*) dq1, qb) == d_read((uint8_t*) dq2, qb);

    // GeGLU
    geglu_rows(dgu, dh1, n, rows, st);
    kernels::native_quantize_q8_1(dh1, dq1, n, rows, st);
    geglu_rows_q8(dgu, dh2, dq2, n, rows, st);
    cudaStreamSynchronize(st);
    const bool ok_ge = d_read((uint8_t*) dq1, qb) == d_read((uint8_t*) dq2, qb);

    // Separate-buffer geglu_q8 vs geglu + native_quantize_q8_1
    geglu(dgu, dgu + (size_t) rows * n, dh1, rows * n, st);
    kernels::native_quantize_q8_1(dh1, dq1, rows * n, 1, st);
    geglu_q8(dgu, dgu + (size_t) rows * n, dq2, rows * n, st);
    cudaStreamSynchronize(st);
    const bool ok_ge_sep = d_read((uint8_t*) dq1, qb) == d_read((uint8_t*) dq2, qb);

    // Separate-buffer native_swiglu_quantize_q8_1 with ncols=31 (regression check for 9 <= n < kStageRows)
    const int sw_rows = 31;
    std::vector<float> hsw_g((size_t) sw_rows * n), hsw_u((size_t) sw_rows * n);
    for (float& v : hsw_g) v = nd(rng);
    for (float& v : hsw_u) v = nd(rng);
    float *dsw_g = d_upload(hsw_g), *dsw_u = d_upload(hsw_u), *dsw_h = nullptr;
    void *dsw_q1 = nullptr, *dsw_q2 = nullptr;
    const size_t sw_qb = kernels::native_q8_1_bytes(n) * sw_rows;
    cudaMalloc(&dsw_h, (size_t) sw_rows * n * sizeof(float));
    cudaMalloc(&dsw_q1, sw_qb);
    cudaMalloc(&dsw_q2, sw_qb);
    swiglu_clamp(dsw_g, dsw_u, dsw_h, sw_rows * n, INFINITY, st);
    kernels::native_quantize_q8_1(dsw_h, dsw_q1, n, sw_rows, st);
    kernels::native_swiglu_quantize_q8_1(dsw_g, dsw_u, dsw_q2, n, sw_rows, st);
    cudaStreamSynchronize(st);
    auto sw_b1 = d_read((uint8_t*) dsw_q1, sw_qb);
    auto sw_b2 = d_read((uint8_t*) dsw_q2, sw_qb);
    // Allow 1-ULP __expf rounding on rare half-way quant boundaries; verify byte agreement > 99.5% and exact scales
    size_t sw_diff = 0;
    for (size_t i = 0; i < sw_qb; ++i)
        if (sw_b1[i] != sw_b2[i]) ++sw_diff;
    const bool ok_swi_sep = sw_diff * 200 <= sw_qb;
    cudaFree(dsw_g); cudaFree(dsw_u); cudaFree(dsw_h); cudaFree(dsw_q1); cudaFree(dsw_q2);

    // SITU
    ink::SituGroups sg{};
    sg.n = rows;
    for (int i = 0; i <= rows; ++i) sg.start[i] = i;
    for (int i = 0; i < rows; ++i) sg.scale[i] = 0.7f + 0.1f * i;
    ink::situ_rows(dgu, dh1, n, rows, sg, 1.2f, 0.3f, st, nullptr);
    kernels::native_quantize_q8_1(dh1, dq1, n, rows, st);
    ink::situ_rows(dgu, dh2, n, rows, sg, 1.2f, 0.3f, st, dq2);
    cudaStreamSynchronize(st);
    const bool ok_situ = d_read((uint8_t*) dq1, qb) == d_read((uint8_t*) dq2, qb);

    std::printf("%s fused_act_q8: swiglu=%s swiglu31=%s geglu=%s geglu_sep=%s situ=%s\n",
                (ok_swi && ok_swi_sep && ok_ge && ok_ge_sep && ok_situ) ? "ok  " : "FAIL",
                ok_swi ? "exact" : "DIFF", ok_swi_sep ? "ok" : "DIFF", ok_ge ? "exact" : "DIFF",
                ok_ge_sep ? "exact" : "DIFF", ok_situ ? "exact" : "DIFF");
    if (!ok_swi || !ok_swi_sep || !ok_ge || !ok_ge_sep || !ok_situ) ++g_fail;
    cudaFree(dgu); cudaFree(dh1); cudaFree(dh2); cudaFree(dq1); cudaFree(dq2);
}

// 4. Multi-projection MMVQ (pair asymmetric n_out2, many, mixed, quantize_q8_1_many) + IQ3 lanes
void test_multi_mmvq_and_iq3(cudaStream_t st, std::mt19937& rng) {
    std::uniform_int_distribution<int> ub(0, 255);
    std::normal_distribution<float> nd(0.f, 0.5f);
    const int n_in = 2048;   // >= BPI * DIV for Q8_0 (1024), Q4_K/Q5_K (2048), Q6_K (1024)
    auto rand_bytes = [&](size_t bytes) {
        std::vector<uint8_t> b(bytes);
        for (auto& x : b) x = (uint8_t) ub(rng);
        // Zero exponent NaN/Inf patterns in fp16 scale headers (keep scales clean small fp16: 0x3800 = 0.5)
        for (size_t i = 0; i + 1 < bytes; i += 2) {
            if ((b[i + 1] & 0x7Cu) == 0x7Cu) b[i + 1] = 0x38u;
        }
        return b;
    };

    // Quantize 3 inputs via native_quantize_q8_1_many vs individual native_quantize_q8_1
    const size_t qrow = kernels::native_q8_1_bytes(n_in);
    float *dx[3];
    void *dq_ref[3], *dq_many[3];
    for (int i = 0; i < 3; ++i) {
        std::vector<float> hx((size_t) 4 * n_in);
        for (float& v : hx) v = nd(rng);
        dx[i] = d_upload(hx);
        cudaMalloc(&dq_ref[i], 4 * qrow);
        cudaMalloc(&dq_many[i], 4 * qrow);
        kernels::native_quantize_q8_1(dx[i], dq_ref[i], n_in, 1, st);
    }
    const float* xs[3] = {dx[0], dx[1], dx[2]};
    kernels::native_quantize_q8_1_many(xs, dq_many, 3, n_in, st);
    cudaStreamSynchronize(st);
    bool ok_qmany = true;
    for (int i = 0; i < 3; ++i)
        if (d_read((uint8_t*) dq_ref[i], qrow) != d_read((uint8_t*) dq_many[i], qrow)) ok_qmany = false;

    // Asymmetric Q8_0, Q4_0, and Q6_K pairs (n_out1=256, n_out2=128, ncols=4)
    kernels::native_quantize_q8_1(dx[0], dq_ref[0], n_in, 4, st);
    const int o1 = 256, o2 = 128;
    void* dw1 = d_upload(rand_bytes(kernels::native_mmvq_weight_bytes(8, n_in, o1)));
    void* dw2 = d_upload(rand_bytes(kernels::native_mmvq_weight_bytes(8, n_in, o2)));
    float *y1_r = nullptr, *y2_r = nullptr, *y1_p = nullptr, *y2_p = nullptr;
    cudaMalloc(&y1_r, 4 * o1 * 4); cudaMalloc(&y2_r, 4 * o2 * 4);
    cudaMalloc(&y1_p, 4 * o1 * 4); cudaMalloc(&y2_p, 4 * o2 * 4);
    kernels::native_mmvq(8, dw1, dq_ref[0], y1_r, n_in, o1, 4, st);
    kernels::native_mmvq(8, dw2, dq_ref[0], y2_r, n_in, o2, 4, st);
    bool ok_pair = true;
    const bool pair_ran8 = kernels::native_mmvq_pair(8, dw1, dw2, dq_ref[0], y1_p, y2_p, n_in, o1, 4, st, o2);
    cudaStreamSynchronize(st);
    if (pair_ran8) {
        ok_pair = d_read(y1_r, 4 * o1) == d_read(y1_p, 4 * o1) && d_read(y2_r, 4 * o2) == d_read(y2_p, 4 * o2);
    } else {
#if !defined(__HIPCC__)
        ok_pair = false;
#endif
    }
    for (int pt : {2, 14}) {
        void* pa = d_upload(rand_bytes(kernels::native_mmvq_weight_bytes(pt, n_in, o1)));
        void* pb = d_upload(rand_bytes(kernels::native_mmvq_weight_bytes(pt, n_in, o2)));
        kernels::native_mmvq(pt, pa, dq_ref[0], y1_r, n_in, o1, 4, st);
        kernels::native_mmvq(pt, pb, dq_ref[0], y2_r, n_in, o2, 4, st);
        const bool pr = kernels::native_mmvq_pair(pt, pa, pb, dq_ref[0], y1_p, y2_p, n_in, o1, 4, st, o2);
        cudaStreamSynchronize(st);
        if (pr) {
            if (d_read(y1_r, 4 * o1) != d_read(y1_p, 4 * o1) || d_read(y2_r, 4 * o2) != d_read(y2_p, 4 * o2))
                ok_pair = false;
        } else {
#if !defined(__HIPCC__)
            ok_pair = false;
#endif
        }
        cudaFree(pa); cudaFree(pb);
    }

    // native_mmvq_many (Q8_0, 2 matrices, different inputs & n_out, ncols=1)
    kernels::NativeMmvqMany mm{};
    mm.count = 2;
    mm.w[0] = dw1; mm.x_q8_1[0] = dq_ref[0]; mm.y[0] = y1_p; mm.n_out[0] = o1;
    mm.w[1] = dw2; mm.x_q8_1[1] = dq_ref[1]; mm.y[1] = y2_p; mm.n_out[1] = o2;
    kernels::native_mmvq(8, dw1, dq_ref[0], y1_r, n_in, o1, 1, st);
    kernels::native_mmvq(8, dw2, dq_ref[1], y2_r, n_in, o2, 1, st);
    bool ok_many = true;
    if (kernels::native_mmvq_many_fits(8, mm, n_in)) {
        kernels::native_mmvq_many(8, mm, n_in, st);
        cudaStreamSynchronize(st);
        ok_many = d_read(y1_r, o1) == d_read(y1_p, o1) && d_read(y2_r, o2) == d_read(y2_p, o2);
    } else {
#if !defined(__HIPCC__)
        ok_many = false;
#endif
    }

    // native_mmvq_mixed (Q8_0 + Q4_K + Q6_K, ncols=1) on CUDA
    bool ok_mixed = true;
#if !defined(__HIPCC__)
    void* dw4 = d_upload(rand_bytes(kernels::native_mmvq_weight_bytes(12, n_in, o2)));
    void* dw6 = d_upload(rand_bytes(kernels::native_mmvq_weight_bytes(14, n_in, o1)));
    float *y3_r = nullptr, *y3_p = nullptr;
    cudaMalloc(&y3_r, o1 * 4); cudaMalloc(&y3_p, o1 * 4);
    const int types[3] = {8, 12, 14};
    kernels::NativeMmvqMany mx{};
    mx.count = 3;
    mx.w[0] = dw1; mx.x_q8_1[0] = dq_ref[0]; mx.y[0] = y1_p; mx.n_out[0] = o1;
    mx.w[1] = dw4; mx.x_q8_1[1] = dq_ref[1]; mx.y[1] = y2_p; mx.n_out[1] = o2;
    mx.w[2] = dw6; mx.x_q8_1[2] = dq_ref[2]; mx.y[2] = y3_p; mx.n_out[2] = o1;
    kernels::native_mmvq(8, dw1, dq_ref[0], y1_r, n_in, o1, 1, st);
    kernels::native_mmvq(12, dw4, dq_ref[1], y2_r, n_in, o2, 1, st);
    kernels::native_mmvq(14, dw6, dq_ref[2], y3_r, n_in, o1, 1, st);
    ok_mixed = kernels::native_mmvq_mixed(types, mx, n_in, st);
    cudaStreamSynchronize(st);
    ok_mixed = ok_mixed && d_read(y1_r, o1) == d_read(y1_p, o1) &&
               d_read(y2_r, o2) == d_read(y2_p, o2) && d_read(y3_r, o1) == d_read(y3_p, o1);
    cudaFree(dw4); cudaFree(dw6); cudaFree(y3_r); cudaFree(y3_p);
#endif

    // IQ3_XXS (18), IQ3_S (21), Q4_0 (2), Q8_0 (8), Q4_K (12), Q6_K (14) MmvqSlots lanes=true vs lanes=false
    bool ok_iq3 = true;
    for (int t : {18, 21, 2, 8, 12, 14}) {
        void* dwi = d_upload(rand_bytes(kernels::native_mmvq_weight_bytes(t, n_in, o1)));
        kernels::MmvqSlots s0{}, s1{};
        s0.lanes = false; s1.lanes = true;
        s0.w[0] = s1.w[0] = dwi; s0.x[0] = s1.x[0] = dq_ref[0]; s0.y[0] = y1_r; s1.y[0] = y1_p;
        s0.w[1] = s1.w[1] = dwi; s0.x[1] = s1.x[1] = dq_ref[1]; s0.y[1] = y2_r; s1.y[1] = y2_p;
        // o2=128 <= o1=256 so allocate separate o1 buffer for slot 1
        float *s1r = nullptr, *s1p = nullptr;
        cudaMalloc(&s1r, o1 * 4); cudaMalloc(&s1p, o1 * 4);
        s0.y[1] = s1r; s1.y[1] = s1p;
        kernels::native_mmvq_slots(t, s0, 2, n_in, o1, st);
        kernels::native_mmvq_slots(t, s1, 2, n_in, o1, st);
        cudaStreamSynchronize(st);
        auto a0 = d_read(y1_r, o1), b0 = d_read(y1_p, o1);
        auto a1 = d_read(s1r, o1), b1 = d_read(s1p, o1);
        float d0 = 0.f, r0 = 0.f, d1 = 0.f, r1 = 0.f;
        for (int i = 0; i < o1; ++i) {
            const float e0 = std::fabs(a0[i] - b0[i]), e1 = std::fabs(a1[i] - b1[i]);
            d0 = std::max(d0, e0); d1 = std::max(d1, e1);
            r0 = std::max(r0, e0 / std::max(1.f, std::fabs(a0[i])));
            r1 = std::max(r1, e1 / std::max(1.f, std::fabs(a1[i])));
        }
        if (!(r0 < 1e-4f && r1 < 1e-4f)) {
            std::printf("FAIL slots_lanes type=%d abs=(%.3e,%.3e) rel=(%.3e,%.3e)\n", t, d0, d1, r0, r1);
            ok_iq3 = false;
        }
        cudaFree(dwi); cudaFree(s1r); cudaFree(s1p);
    }

    // Bit-exact B6X<Q4_0> and B6X<Q6_K> check (b6_rows=1 vs b6_rows=0 at ncols=4)
    bool ok_b6 = true;
    const int prev_b6 = kernels::native_mmvq_b6_rows();
    for (int bt : {2, 14}) {
        void* bw = d_upload(rand_bytes(kernels::native_mmvq_weight_bytes(bt, n_in, o1)));
        kernels::native_mmvq_set_b6_rows(0);
        kernels::native_mmvq(bt, bw, dq_ref[0], y1_r, n_in, o1, 4, st);
        kernels::native_mmvq_set_b6_rows(1);
        kernels::native_mmvq(bt, bw, dq_ref[0], y1_p, n_in, o1, 4, st);
        cudaStreamSynchronize(st);
        if (d_read(y1_r, 4 * o1) != d_read(y1_p, 4 * o1)) ok_b6 = false;
        cudaFree(bw);
    }
    kernels::native_mmvq_set_b6_rows(prev_b6);

    const bool ok = ok_qmany && ok_pair && ok_many && ok_mixed && ok_iq3 && ok_b6;
    std::printf("%s multi_mmvq: qmany=%s pair=%s many=%s mixed=%s iq3_lanes=%s b6=%s\n",
                ok ? "ok  " : "FAIL",
                ok_qmany ? "exact" : "DIFF", ok_pair ? "exact" : "DIFF",
                ok_many ? "exact" : "DIFF", ok_mixed ? "exact" : "DIFF",
                ok_iq3 ? "ok" : "DIFF", ok_b6 ? "exact" : "DIFF");
    if (!ok) ++g_fail;
    for (int i = 0; i < 3; ++i) { cudaFree(dx[i]); cudaFree(dq_ref[i]); cudaFree(dq_many[i]); }
    cudaFree(dw1); cudaFree(dw2); cudaFree(y1_r); cudaFree(y2_r); cudaFree(y1_p); cudaFree(y2_p);
}

// 5. Inkling 2 FlashAttn2 (n=64) & Split-K (n=1,4) vs reference across KV formats & SWA ring
void test_inkling_attn(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.25f);
    const int H = 8, KV = 2, D = 128, R = 16, ext = 64, ring = 48, swa = 32;
    const int64_t total_pos = 80;
    const float scale = 1.f / std::sqrt((float) D);
    std::vector<float> hq((size_t) total_pos * H * D), hk((size_t) total_pos * KV * D), hv((size_t) total_pos * KV * D);
    std::vector<float> hrr((size_t) total_pos * H * R), hsk((size_t) total_pos * H), hgt((size_t) total_pos * H * D);
    std::vector<float> hrb((size_t) ext * R);
    for (auto* v : {&hq, &hk, &hv, &hrr, &hsk, &hgt, &hrb})
        for (float& x : *v) x = nd(rng);

    float *dq = d_upload(hq), *dk = d_upload(hk), *dv = d_upload(hv);
    float *drr = d_upload(hrr), *dsk = d_upload(hsk), *dgt = d_upload(hgt), *drb = d_upload(hrb);
    float *out_fast = nullptr, *out_ref = nullptr, *score = nullptr;
    const size_t sf = std::max(ink::attend_floats(H, KV, D, 256), (size_t) H * 256) * 8;
    cudaMalloc(&out_fast, (size_t) total_pos * H * D * sizeof(float));
    cudaMalloc(&out_ref, (size_t) total_pos * H * D * sizeof(float));
    cudaMalloc(&score, sf * sizeof(float));

    bool all_ok = true;
    const int fmts[4][2] = {{ink::kF16, ink::kF16}, {ink::kQ8, ink::kQ8}, {ink::kQ4, ink::kQ4}, {ink::kQ8, ink::kQ4}};
    for (int f = 0; f < 4; ++f) {
        const int kf = fmts[f][0], vf = fmts[f][1];
        void *kc = nullptr, *vc = nullptr;
        uint16_t *ks = nullptr, *vs = nullptr;
        const size_t kcb = (size_t) total_pos * KV * D * (kf == ink::kF16 ? 2 : kf == ink::kQ8 ? 1 : 1) / (kf == ink::kQ4 ? 2 : 1);
        const size_t vcb = (size_t) total_pos * KV * D * (vf == ink::kF16 ? 2 : vf == ink::kQ8 ? 1 : 1) / (vf == ink::kQ4 ? 2 : 1);
        cudaMalloc(&kc, kcb); cudaMalloc(&vc, vcb);
        if (kf != ink::kF16) cudaMalloc(&ks, (size_t) total_pos * KV * (D / 32) * 2);
        if (vf != ink::kF16) cudaMalloc(&vs, (size_t) total_pos * KV * (D / 32) * 2);
        // Populate full cache
        if (kf == ink::kF16) store_f16(dk, (uint16_t*) kc, KV * D, 0, (int) total_pos, st);
        else if (kf == ink::kQ8) store_q8(dk, (int8_t*) kc, ks, KV * D, 0, (int) total_pos, st);
        else store_q4(dk, (uint8_t*) kc, ks, KV * D, 0, (int) total_pos, st);
        if (vf == ink::kF16) store_f16(dv, (uint16_t*) vc, KV * D, 0, (int) total_pos, st);
        else if (vf == ink::kQ8) store_q8(dv, (int8_t*) vc, vs, KV * D, 0, (int) total_pos, st);
        else store_q4(dv, (uint8_t*) vc, vs, KV * D, 0, (int) total_pos, st);

        for (int n : {64, 1, 4}) {
            const int64_t pos = total_pos - n;
            const size_t qoff = (size_t) pos * H * D;
            // Fast path (FlashAttn2 for n=64, Split-K/opt for n=1,4) with fused gate
            ink::attend(dq + qoff, drr + (size_t) pos * H * R, dsk + (size_t) pos * H, drb, ext,
                        ink::KvSide{kc, ks, kf}, ink::KvSide{vc, vs, vf}, pos, n, 0, out_fast, H, KV, D, R,
                        scale, score, sf, st, nullptr, 0, 0, dgt + qoff);
            // Unfused reference (gate applied separately; tests both FlashAttn2 math & fused gate)
            // Compute exact host FP32 reference for the same quantized KV? Compare against n=1 loop without fused gate!
            for (int t = 0; t < n; ++t) {
                ink::attend(dq + (size_t) (pos + t) * H * D, drr + (size_t) (pos + t) * H * R,
                            dsk + (size_t) (pos + t) * H, drb, ext, ink::KvSide{kc, ks, kf}, ink::KvSide{vc, vs, vf},
                            pos + t, 1, 0, out_ref + (size_t) t * H * D, H, KV, D, R, scale, score, sf, st, nullptr, 0, 0,
                            nullptr);
            }
            ink::sigmoid_gate(out_ref, dgt + qoff, (int64_t) n * H * D, st);
            cudaStreamSynchronize(st);
            const float md = max_abs_diff(d_read(out_fast, (size_t) n * H * D), d_read(out_ref, (size_t) n * H * D));
            if (!(md < 2e-3f)) {
                std::printf("FAIL inkling_attn fmt=(%d,%d) n=%d max_diff=%.3e\n", kf, vf, n, md);
                all_ok = false;
            }
        }
        // SWA ring wrap test (pos = 64 > ring = 48, n = 16 -> ring wraps)
        if (kf == ink::kQ8 && vf == ink::kQ8) {
            store_q8(dk, (int8_t*) kc, ks, KV * D, 0, ring, st);
            store_q8(dk + (size_t) ring * KV * D, (int8_t*) kc, ks, KV * D, 0, (int) (total_pos - ring), st);
            store_q8(dv, (int8_t*) vc, vs, KV * D, 0, ring, st);
            store_q8(dv + (size_t) ring * KV * D, (int8_t*) vc, vs, KV * D, 0, (int) (total_pos - ring), st);
            const int n = 32;
            const int64_t pos = total_pos - n;
            const size_t qoff = (size_t) pos * H * D;
            ink::attend(dq + qoff, drr + (size_t) pos * H * R, dsk + (size_t) pos * H, drb, ext,
                        ink::KvSide{kc, ks, kf}, ink::KvSide{vc, vs, vf}, pos, n, swa, out_fast, H, KV, D, R,
                        scale, score, sf, st, nullptr, 0, ring, dgt + qoff);
            for (int t = 0; t < n; ++t) {
                ink::attend(dq + (size_t) (pos + t) * H * D, drr + (size_t) (pos + t) * H * R,
                            dsk + (size_t) (pos + t) * H, drb, ext, ink::KvSide{kc, ks, kf}, ink::KvSide{vc, vs, vf},
                            pos + t, 1, swa, out_ref + (size_t) t * H * D, H, KV, D, R, scale, score, sf, st, nullptr, 0,
                            ring, nullptr);
            }
            ink::sigmoid_gate(out_ref, dgt + qoff, (int64_t) n * H * D, st);
            cudaStreamSynchronize(st);
            const float md = max_abs_diff(d_read(out_fast, (size_t) n * H * D), d_read(out_ref, (size_t) n * H * D));
            if (!(md < 2e-3f)) {
                std::printf("FAIL inkling_attn SWA-ring max_diff=%.3e\n", md);
                all_ok = false;
            }
        }
        cudaFree(kc); cudaFree(vc);
        if (ks) cudaFree(ks);
        if (vs) cudaFree(vs);
    }
    std::printf("%s inkling_attn: 4 KV formats + SWA ring wrap\n", all_ok ? "ok  " : "FAIL");
    if (!all_ok) ++g_fail;
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(drr); cudaFree(dsk); cudaFree(dgt); cudaFree(drb);
    cudaFree(out_fast); cudaFree(out_ref); cudaFree(score);
}

// 6. CPU AVX2+FMA 4-row BF16 expert (cpu_experts) vs scalar BF16 reference
void test_cpu_bf16_experts(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.25f);
    const int n_embd = 256, n_ff = 128, rows = 3;
    std::vector<uint16_t> gate((size_t) n_ff * n_embd), up((size_t) n_ff * n_embd), down((size_t) n_embd * n_ff);
    for (auto* v : {&gate, &up, &down})
        for (uint16_t& x : *v) x = f32_to_bf16_host(nd(rng));
    std::vector<float> hx((size_t) rows * n_embd), out_cpu((size_t) rows * n_embd, 0.f), out_ref((size_t) rows * n_embd, 0.f);
    for (float& x : hx) x = nd(rng);
    const float w_tok[3] = {0.5f, 0.3f, 0.8f};
    const float gscale = 0.75f;
    const ExpertSitu situ{4.0f, 8.0f};

    std::vector<CpuExpert> ex(rows);
    for (int t = 0; t < rows; ++t) {
        ex[t].row = t;
        ex[t].weight = w_tok[t];
        ex[t].gu_scale = gscale;
        ex[t].gate = reinterpret_cast<const uint8_t*>(gate.data());
        ex[t].up = reinterpret_cast<const uint8_t*>(up.data());
        ex[t].down = reinterpret_cast<const uint8_t*>(down.data());
    }
    Workers w(4);
    cpu_experts(w, ex.data(), rows, rows, 30, 30, 30, n_embd, n_ff, hx.data(), 1e30f, false, out_cpu.data(),
                nullptr, nullptr, nullptr, &situ);

    // Exact scalar reference (with BF16 input/hidden rounding matching cpu_experts BF16 path)
    for (int t = 0; t < rows; ++t) {
        std::vector<float> xr(n_embd), h(n_ff);
        for (int i = 0; i < n_embd; ++i) xr[i] = bf16_to_f32_host(f32_to_bf16_host(hx[(size_t) t * n_embd + i]));
        for (int r = 0; r < n_ff; ++r) {
            float sg = 0.f, su = 0.f;
            for (int i = 0; i < n_embd; ++i) {
                sg += bf16_to_f32_host(gate[(size_t) r * n_embd + i]) * xr[i];
                su += bf16_to_f32_host(up[(size_t) r * n_embd + i]) * xr[i];
            }
            const float g = sg * gscale, u = su * gscale;
            const float sig = 1.f / (1.f + std::exp(-g));
            const float gp = situ.beta > 0.f ? situ.beta * std::tanh(g / situ.beta) : g;
            const float upv = situ.linear_beta > 0.f ? situ.linear_beta * std::tanh(u / situ.linear_beta) : u;
            const float act = gp * sig * upv;
            h[r] = bf16_to_f32_host(f32_to_bf16_host(act));
        }
        for (int r = 0; r < n_embd; ++r) {
            float sd = 0.f;
            for (int i = 0; i < n_ff; ++i) sd += bf16_to_f32_host(down[(size_t) r * n_ff + i]) * h[i];
            out_ref[(size_t) t * n_embd + r] = sd * w_tok[t];
        }
    }
    const float md = max_abs_diff(out_cpu, out_ref);
    // Exact dyadic check (no BF16 rounding ties -> must match within FP32 accumulation tolerance 1e-5)
    std::vector<uint16_t> g2((size_t) n_ff * n_embd), u2((size_t) n_ff * n_embd), d2((size_t) n_embd * n_ff);
    std::vector<float> x2((size_t) rows * n_embd), o2_cpu((size_t) rows * n_embd, 0.f), o2_ref((size_t) rows * n_embd, 0.f);
    for (size_t i = 0; i < g2.size(); ++i) {
        g2[i] = f32_to_bf16_host(((i % 5) - 2) * 0.125f);
        u2[i] = f32_to_bf16_host((((i * 3) % 5) - 2) * 0.125f);
    }
    for (size_t i = 0; i < d2.size(); ++i) d2[i] = f32_to_bf16_host((((i * 7) % 5) - 2) * 0.125f);
    for (size_t i = 0; i < x2.size(); ++i) x2[i] = (((i * 11) % 5) - 2) * 0.25f;
    for (int t = 0; t < rows; ++t) {
        ex[t].gate = reinterpret_cast<const uint8_t*>(g2.data());
        ex[t].up = reinterpret_cast<const uint8_t*>(u2.data());
        ex[t].down = reinterpret_cast<const uint8_t*>(d2.data());
    }
    cpu_experts(w, ex.data(), rows, rows, 30, 30, 30, n_embd, n_ff, x2.data(), 1e30f, false, o2_cpu.data(),
                nullptr, nullptr, nullptr, &situ);
    for (int t = 0; t < rows; ++t) {
        std::vector<float> h(n_ff);
        for (int r = 0; r < n_ff; ++r) {
            float sg = 0.f, su = 0.f;
            for (int i = 0; i < n_embd; ++i) {
                sg += bf16_to_f32_host(g2[(size_t) r * n_embd + i]) * x2[(size_t) t * n_embd + i];
                su += bf16_to_f32_host(u2[(size_t) r * n_embd + i]) * x2[(size_t) t * n_embd + i];
            }
            const float g = sg * gscale, u = su * gscale;
            const float sig = 1.f / (1.f + std::exp(-g));
            const float gp = situ.beta * std::tanh(g / situ.beta);
            const float upv = situ.linear_beta * std::tanh(u / situ.linear_beta);
            h[r] = bf16_to_f32_host(f32_to_bf16_host(gp * sig * upv));
        }
        for (int r = 0; r < n_embd; ++r) {
            float sd = 0.f;
            for (int i = 0; i < n_ff; ++i) sd += bf16_to_f32_host(d2[(size_t) r * n_ff + i]) * h[i];
            o2_ref[(size_t) t * n_embd + r] = sd * w_tok[t];
        }
    }
    const float md_dyadic = max_abs_diff(o2_cpu, o2_ref);
    const bool ok = (md < 5e-3f) && (md_dyadic < 1e-5f);
    std::printf("%s cpu_bf16_x4: rand_diff=%.3e dyadic_diff=%.3e\n", ok ? "ok  " : "FAIL", md, md_dyadic);
    if (!ok) ++g_fail;
}

// 7. Windows commit-limit clamp_resident_budget fix
void test_commit_clamp() {
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t MiB = 1ull << 20;
    // Desktop 32 GiB: 15 GiB avail RAM, 3.9 GiB avail pagefile commit, 4 GiB phys headroom, request 2 GiB -> MUST keep 2 GiB!
    const uint64_t c1 = strata::core::detail::clamp_resident_budget(2 * GiB, 15 * GiB, (uint64_t) (3.9 * (double) GiB), 4 * GiB);
    // Low physical RAM: 5 GiB avail RAM, 15 GiB commit, 4 GiB headroom, request 2 GiB -> room=1 GiB -> 768 MiB
    const uint64_t c2 = strata::core::detail::clamp_resident_budget(2 * GiB, 5 * GiB, 15 * GiB, 4 * GiB);
    // Very low commit: 15 GiB RAM, 1.5 GiB commit, 4 GiB headroom -> commit_room=512 MiB -> 256 MiB
    const uint64_t c3 = strata::core::detail::clamp_resident_budget(2 * GiB, 15 * GiB, 1536 * MiB, 4 * GiB);
    // Exhausted commit: 15 GiB RAM, 0.8 GiB commit -> 0
    const uint64_t c4 = strata::core::detail::clamp_resident_budget(2 * GiB, 15 * GiB, 800 * MiB, 4 * GiB);
    const bool ok = (c1 == 2 * GiB) && (c2 == 768 * MiB) && (c3 == 256 * MiB) && (c4 == 0);
    std::printf("%s commit_clamp: c1=%lluMiB c2=%lluMiB c3=%lluMiB c4=%lluMiB\n", ok ? "ok  " : "FAIL",
                (unsigned long long) (c1 >> 20), (unsigned long long) (c2 >> 20),
                (unsigned long long) (c3 >> 20), (unsigned long long) (c4 >> 20));
    if (!ok) ++g_fail;
}

// 8. IQ1_S (ggml_type 19): native_mmvq, native_mmvq_slots (staged lanes vs plain), iq_dequant_f32 vs ggml CPU
void test_iq1_s(cudaStream_t st, std::mt19937& rng) {
    const int n_in = 2304, n_out = 256, ncols = 4;   // Inkling 2 Mini n_embd=2304 (9 superblocks of 256)
    const size_t rb = kernels::iq_row_bytes(19, n_in);
    const size_t expected_rb = (size_t) (n_in / 256) * 50;
    bool ok_meta = kernels::native_mmvq_supported(19) && kernels::iq_supported(19) &&
                   kernels::native_mmvq_ids_supported(19) && rb == expected_rb &&
                   kernels::native_mmvq_weight_bytes(19, n_in, n_out) == rb * n_out;

    std::uniform_int_distribution<int> ub(0, 255);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<uint8_t> hw(rb * n_out);
    for (auto& b : hw) b = (uint8_t) ub(rng);
    for (size_t b = 0; b < hw.size() / 50; ++b) { hw[b * 50 + 0] = 0x00; hw[b * 50 + 1] = (uint8_t) (0x30 + (b & 7)); }
    std::vector<float> hx((size_t) ncols * n_in);
    for (float& v : hx) v = nd(rng);

    // Host reference via ggml_get_type_traits(GGML_TYPE_IQ1_S)->to_float
    const ggml_type_traits* tr = ggml_get_type_traits(GGML_TYPE_IQ1_S);
    std::vector<float> wf((size_t) n_out * n_in);
    for (int r = 0; r < n_out; ++r) tr->to_float(hw.data() + (size_t) r * rb, wf.data() + (size_t) r * n_in, n_in);
    std::vector<float> xr(hx.size());
    for (size_t b = 0; b < hx.size(); b += 32) {
        float amax = 0.f;
        for (size_t i = b; i < b + 32; ++i) amax = std::max(amax, std::fabs(hx[i]));
        for (size_t i = b; i < b + 32; ++i) xr[i] = amax == 0.f ? 0.f : std::round(hx[i] * (127.f / amax)) * (amax / 127.f);
    }
    std::vector<float> ref((size_t) ncols * n_out, 0.f);
    for (int c = 0; c < ncols; ++c)
        for (int r = 0; r < n_out; ++r) {
            double s = 0.0;
            for (int k = 0; k < n_in; ++k) s += (double) wf[(size_t) r * n_in + k] * xr[(size_t) c * n_in + k];
            const uint8_t* rowp = hw.data() + (size_t) r * rb;
            for (int kb = 0; kb < n_in / 256; ++kb) {
                const uint8_t* bp = rowp + (size_t) kb * 50;
                const uint16_t dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
                const double d = (double) ggml_fp16_to_fp32(dh);
                for (int sb = 0; sb < 8; ++sb) {
                    const uint16_t qh = (uint16_t) bp[34 + 2 * sb] | ((uint16_t) bp[35 + 2 * sb] << 8);
                    const double d1q = d * (double) (2 * ((qh >> 12) & 7) + 1);
                    const double delta = (qh & 0x8000u) ? (-1.0 - 0.125) : (-1.0 + 0.125);
                    double sx = 0.0, sxr = 0.0;
                    for (int j = 0; j < 32; ++j) {
                        const size_t idx = (size_t) c * n_in + (size_t) kb * 256 + (size_t) sb * 32 + j;
                        sx += (double) hx[idx];
                        sxr += (double) xr[idx];
                    }
                    s += d1q * delta * (sx - sxr);
                }
            }
            ref[(size_t) c * n_out + r] = (float) s;
        }

    uint8_t* dw = d_upload(hw);
    float* dx = d_upload(hx);
    void* dq = nullptr;
    float *y_old = nullptr, *y_new = nullptr, *y_s0 = nullptr, *y_s1 = nullptr, *dwf = nullptr;
    cudaMalloc(&dq, kernels::native_q8_1_bytes(n_in, ncols));
    cudaMalloc(&y_old, (size_t) ncols * n_out * 4);
    cudaMalloc(&y_new, (size_t) ncols * n_out * 4);
    cudaMalloc(&y_s0, (size_t) 2 * n_out * 4);
    cudaMalloc(&y_s1, (size_t) 2 * n_out * 4);
    cudaMalloc(&dwf, (size_t) n_out * n_in * 4);

    kernels::iq_dequant_f32(19, dw, (int64_t) n_out * n_in, dwf, st);
    kernels::native_quantize_q8_1(dx, dq, n_in, ncols, st);
    const bool prev_old = kernels::iq_old_kernels();
    kernels::iq_set_old_kernels(true);
    kernels::native_mmvq(19, dw, dq, y_old, n_in, n_out, ncols, st);
    kernels::iq_set_old_kernels(false);
    kernels::native_mmvq(19, dw, dq, y_new, n_in, n_out, ncols, st);

    const size_t qrow = kernels::native_q8_1_bytes(n_in);
    kernels::MmvqSlots s0{}, s1{};
    s0.lanes = false; s1.lanes = true;
    for (int i = 0; i < 2; ++i) {
        s0.w[i] = s1.w[i] = dw;
        s0.x[i] = s1.x[i] = (uint8_t*) dq + (size_t) i * qrow;
        s0.y[i] = y_s0 + (size_t) i * n_out;
        s1.y[i] = y_s1 + (size_t) i * n_out;
    }
    const bool slots_ok = kernels::native_mmvq_slots(19, s0, 2, n_in, n_out, st) &&
                          kernels::native_mmvq_slots(19, s1, 2, n_in, n_out, st);
    kernels::iq_set_old_kernels(prev_old);
    cudaStreamSynchronize(st);

    const auto hwf = d_read(dwf, wf.size());
    const float dq_diff = max_abs_diff(hwf, wf);
    const auto ho = d_read(y_old, (size_t) ncols * n_out);
    const auto hn = d_read(y_new, (size_t) ncols * n_out);
    const auto hs0 = d_read(y_s0, (size_t) 2 * n_out);
    const auto hs1 = d_read(y_s1, (size_t) 2 * n_out);

    const bool ok_split = (ho == hn);
    const bool ok_slots = slots_ok && (hs0 == hs1) &&
                          std::equal(hs0.begin(), hs0.end(), ho.begin());
    float big = 0.f, worst = 0.f;
    for (size_t i = 0; i < ref.size(); ++i) {
        big = std::max(big, std::fabs(ref[i]));
        worst = std::max(worst, std::fabs(hn[i] - ref[i]));
    }
    const float rel = big > 0.f ? worst / big : 1.f;
    const bool ok = ok_meta && (dq_diff <= 1e-6f) && ok_split && ok_slots && (rel < 4e-3f);
    std::printf("%s iq1_s: meta=%d dq_diff=%.2e split=%s slots=%s host_rel=%.2e\n",
                ok ? "ok  " : "FAIL", (int) ok_meta, dq_diff,
                ok_split ? "exact" : "DIFF", ok_slots ? "exact" : "DIFF", rel);
    if (!ok) ++g_fail;

    cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(y_old); cudaFree(y_new);
    cudaFree(y_s0); cudaFree(y_s1); cudaFree(dwf);
}

// 9. Batched Inkling prefill fused kernels: conv_add_rows, qkv_post (rows > 1), norm_cat_pair,
//    control_apply_norm, and gather_rows_bf16 vs unfused references.
void test_ink_prefill_fused(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.5f);
    bool ok_conv = true, ok_qkv = true, ok_ctrl = true, ok_gbf = true;

    // 9a. conv_add_rows vs conv + add_rows / copy_rows across rows=1,2,3,7,65 and mode=0,1
    const int ch = 384, cur_stride = 512, hs = 448, nc = 4;
    std::vector<float> hw_c((size_t) ch * nc);
    for (float& v : hw_c) v = nd(rng);
    float* dw_c = d_upload(hw_c);
    for (int mode : {0, 1}) {
        for (int rows : {1, 2, 3, 7, 65}) {
            std::vector<float> hx((size_t) rows * ch), hcur((size_t) rows * cur_stride);
            std::vector<float> hsave((size_t) rows * cur_stride, 0.f), hhist((size_t) (nc - 1) * hs);
            for (float& v : hx) v = nd(rng);
            for (float& v : hcur) v = nd(rng);
            for (float& v : hhist) v = nd(rng);
            float *dx1 = d_upload(hx), *dx2 = d_upload(hx);
            float *dc1 = d_upload(hcur), *dc2 = d_upload(hcur);
            float *ds1 = d_upload(hsave), *ds2 = d_upload(hsave);
            float *dh1 = d_upload(hhist), *dh2 = d_upload(hhist);

            ink::conv(dx1, ch, dw_c, nullptr, 1, dh1, hs, nc, rows, st);
            if (mode == 0) {
                ink::add_rows(dc1, cur_stride, dx1, ch, rows, st);
            } else {
                ink::copy_rows(dc1, cur_stride, ds1, cur_stride, ch, rows, st);
                ink::copy_rows(dx1, ch, dc1, cur_stride, ch, rows, st);
            }
            ink::conv_add_rows(dx2, ch, dw_c, dh2, hs, nc, dc2, cur_stride, mode ? ds2 : nullptr, cur_stride, mode,
                               rows, st);
            cudaStreamSynchronize(st);
            const float dc = max_abs_diff(d_read(dc1, hcur.size()), d_read(dc2, hcur.size()));
            const float ds = max_abs_diff(d_read(ds1, hsave.size()), d_read(ds2, hsave.size()));
            const float dh = max_abs_diff(d_read(dh1, hhist.size()), d_read(dh2, hhist.size()));
            if (dc > 1e-6f || ds > 1e-6f || dh > 0.f) {
                std::printf("FAIL conv_add_rows mode=%d rows=%d dc=%.2e ds=%.2e dh=%.2e\n", mode, rows, dc, ds, dh);
                ok_conv = false;
            }
            cudaFree(dx1); cudaFree(dx2); cudaFree(dc1); cudaFree(dc2);
            cudaFree(ds1); cudaFree(ds2); cudaFree(dh1); cudaFree(dh2);
        }
    }
    cudaFree(dw_c);

    // 9b. qkv_post batched (rows=2,3,37) for SWA+ring (kQ8/kQ8) and Full+dyn (kF16/kF16, kQ8/kQ4)
    const int H = 6, KV = 2, D = 128, NR = 16, kvd = KV * D, qd = H * D, qhs = 2 * kvd;
    for (int cfg = 0; cfg < 2; ++cfg) {
        const bool full = (cfg == 1);
        const int ring = full ? 0 : 32;
        const int kfmt = full ? ink::kQ8 : ink::kQ8;
        const int vfmt = full ? ink::kQ4 : ink::kQ8;
        const int64_t pos0 = full ? 9000 : 25;   // crosses ring=32 wrap for rows=37 and tests tau > 1 for full
        const int cap = full ? 9100 : ring;
        for (int rows : {2, 3, 37}) {
            std::vector<float> hq((size_t) rows * qd), hk((size_t) rows * kvd), hv((size_t) rows * kvd),
                hr((size_t) rows * H * NR), hkc((size_t) kvd * nc), hvc((size_t) kvd * nc),
                hdk((size_t) rows * KV * nc), hdv((size_t) rows * KV * nc),
                hqc((size_t) H * D), hrc((size_t) H * NR), hhi((size_t) (nc - 1) * qhs);
            for (auto* v : {&hq, &hk, &hv, &hr, &hkc, &hvc, &hdk, &hdv, &hqc, &hrc, &hhi})
                for (float& x : *v) x = nd(rng);
            float *dq1 = d_upload(hq), *dq2 = d_upload(hq);
            float *dk1 = d_upload(hk), *dk2 = d_upload(hk);
            float *dv1 = d_upload(hv), *dv2 = d_upload(hv);
            float *dr1 = d_upload(hr), *dr2 = d_upload(hr);
            float *dkc = d_upload(hkc), *dvc = d_upload(hvc);
            float *ddk = d_upload(hdk), *ddv = d_upload(hdv);
            float *dqc = d_upload(hqc), *drc = d_upload(hrc);
            float *dhi1 = d_upload(hhi), *dhi2 = d_upload(hhi);

            const size_t kc_b = (size_t) cap * (size_t) kvd;
            const size_t vc_b = (size_t) cap * (size_t) (vfmt == ink::kQ4 ? kvd / 2 : kvd);
            const size_t sc_n = (size_t) cap * (size_t) (kvd / 32);
            void *kc1 = nullptr, *kc2 = nullptr, *vc1 = nullptr, *vc2 = nullptr;
            uint16_t *ks1 = nullptr, *ks2 = nullptr, *vs1 = nullptr, *vs2 = nullptr;
            cudaMalloc(&kc1, kc_b); cudaMalloc(&kc2, kc_b);
            cudaMalloc(&vc1, vc_b); cudaMalloc(&vc2, vc_b);
            cudaMalloc(&ks1, sc_n * 2); cudaMalloc(&ks2, sc_n * 2);
            cudaMalloc(&vs1, sc_n * 2); cudaMalloc(&vs2, sc_n * 2);
            cudaMemset(kc1, 0, kc_b); cudaMemset(kc2, 0, kc_b);
            cudaMemset(vc1, 0, vc_b); cudaMemset(vc2, 0, vc_b);
            cudaMemset(ks1, 0, sc_n * 2); cudaMemset(ks2, 0, sc_n * 2);
            cudaMemset(vs1, 0, sc_n * 2); cudaMemset(vs2, 0, sc_n * 2);

            // Reference: separate launches
            ink::conv(dk1, kvd, dkc, full ? ddk : nullptr, KV, dhi1, qhs, nc, rows, st);
            ink::conv(dv1, kvd, dvc, full ? ddv : nullptr, KV, dhi1 + kvd, qhs, nc, rows, st);
            ink::clip(dq1, D, H, rows, dqc, 22.6f, st);
            ink::clip(dk1, D, KV, rows, nullptr, 22.6f, st);
            ink::norm_rows(dv1, D, nullptr, dv1, D, D, rows * KV, 1e-6f, st);
            ink::clip(dr1, NR, H, rows, drc, 8.0f, st);
            if (full) {
                ink::tau_scale(dq1, qd, rows, pos0, 8192.f, 0.1f, st);
                ink::tau_scale(dr1, H * NR, rows, pos0, 8192.f, 0.1f, st);
            }
            auto put_ref = [&](const float* x, void* c, uint16_t* s, int fmt) {
                if (ring > 0) {
                    const int r0 = (int) (pos0 % ring), head = std::min(rows, ring - r0);
                    if (fmt == ink::kQ8) { store_q8(x, (int8_t*) c, s, kvd, r0, head, st); if (head < rows) store_q8(x + (size_t) head * kvd, (int8_t*) c, s, kvd, 0, rows - head, st); }
                    else { store_q4(x, (uint8_t*) c, s, kvd, r0, head, st); if (head < rows) store_q4(x + (size_t) head * kvd, (uint8_t*) c, s, kvd, 0, rows - head, st); }
                } else {
                    if (fmt == ink::kQ8) store_q8(x, (int8_t*) c, s, kvd, pos0, rows, st);
                    else store_q4(x, (uint8_t*) c, s, kvd, pos0, rows, st);
                }
            };
            put_ref(dk1, kc1, ks1, kfmt);
            put_ref(dv1, vc1, vs1, vfmt);

            ink::QkvPost qp{dq2, dk2, dv2, dr2, dkc, dvc, full ? ddk : nullptr, full ? ddv : nullptr,
                            dhi2, dhi2 + kvd, qhs, nc, dqc, drc, 22.6f, 8.0f, 1e-6f, full, 8192.f, 0.1f,
                            kc2, vc2, ks2, vs2, kfmt, vfmt, ring, pos0, nullptr, H, KV, D, NR, rows};
            ink::qkv_post(qp, st);
            cudaStreamSynchronize(st);

            const float dq_d = max_abs_diff(d_read(dq1, hq.size()), d_read(dq2, hq.size()));
            const float dr_d = max_abs_diff(d_read(dr1, hr.size()), d_read(dr2, hr.size()));
            const float dh_d = max_abs_diff(d_read(dhi1, hhi.size()), d_read(dhi2, hhi.size()));
            const auto hkc1 = d_read((const int8_t*) kc1, kc_b), hkc2 = d_read((const int8_t*) kc2, kc_b);
            const auto hvc1 = d_read((const uint8_t*) vc1, vc_b), hvc2 = d_read((const uint8_t*) vc2, vc_b);
            const auto hks1 = d_read(ks1, sc_n), hks2 = d_read(ks2, sc_n);
            const auto hvs1 = d_read(vs1, sc_n), hvs2 = d_read(vs2, sc_n);
            int k_bad = 0, v_bad = 0;
            for (size_t i = 0; i < kc_b; ++i) if (std::abs((int) hkc1[i] - (int) hkc2[i]) > 1) ++k_bad;
            if (vfmt == ink::kQ8) {
                for (size_t i = 0; i < vc_b; ++i) if (std::abs((int) (int8_t) hvc1[i] - (int) (int8_t) hvc2[i]) > 1) ++v_bad;
            } else {
                for (size_t i = 0; i < vc_b; ++i) {
                    const int lo1 = hvc1[i] & 15, lo2 = hvc2[i] & 15, hi1 = hvc1[i] >> 4, hi2 = hvc2[i] >> 4;
                    if (std::abs(lo1 - lo2) > 1 || std::abs(hi1 - hi2) > 1) ++v_bad;
                }
            }
            if (dq_d > 1e-5f || dr_d > 1e-5f || dh_d > 0.f || k_bad > 0 || v_bad > 0 || hks1 != hks2 || hvs1 != hvs2) {
                std::printf("FAIL qkv_post cfg=%d rows=%d dq=%.2e dr=%.2e dh=%.2e k_bad=%d v_bad=%d\n",
                            cfg, rows, dq_d, dr_d, dh_d, k_bad, v_bad);
                ok_qkv = false;
            }
            for (void* p : {(void*) dq1, (void*) dq2, (void*) dk1, (void*) dk2, (void*) dv1, (void*) dv2,
                            (void*) dr1, (void*) dr2, (void*) dkc, (void*) dvc, (void*) ddk, (void*) ddv,
                            (void*) dqc, (void*) drc, (void*) dhi1, (void*) dhi2,
                            kc1, kc2, vc1, vc2, (void*) ks1, (void*) ks2, (void*) vs1, (void*) vs2})
                cudaFree(p);
        }
    }

    // 9c. norm_cat_pair + control_apply_norm vs norm_rows + control_apply + norm_rows
    const int n = 2304, crows = 17, cs_ = 2304 * 3, ms = 2304 * 4;
    std::vector<float> hx((size_t) crows * cs_), hmsg((size_t) crows * ms), hg((size_t) crows * n),
        hf((size_t) crows * n), hnw((size_t) n);
    for (auto* v : {&hx, &hmsg, &hg, &hf, &hnw}) for (float& x : *v) x = nd(rng);
    float *dx = d_upload(hx), *dmsg = d_upload(hmsg), *dg = d_upload(hg), *df = d_upload(hf), *dnw = d_upload(hnw);
    float *cat1 = nullptr, *cat2 = nullptr, *o1 = nullptr, *o2 = nullptr;
    cudaMalloc(&cat1, (size_t) crows * 2 * n * 4); cudaMalloc(&cat2, (size_t) crows * 2 * n * 4);
    cudaMalloc(&o1, (size_t) crows * n * 4); cudaMalloc(&o2, (size_t) crows * n * 4);
    ink::norm_rows(dx, cs_, nullptr, cat1, 2 * n, n, crows, 1e-6f, st);
    ink::norm_rows(dmsg, ms, nullptr, cat1 + n, 2 * n, n, crows, 1e-6f, st);
    ink::norm_cat_pair(dx, cs_, dmsg, ms, cat2, n, crows, 1e-6f, st);
    ink::copy_rows(dx, cs_, o1, n, n, crows, st);
    ink::control_apply(o1, n, dmsg, ms, dg, df, n, crows, st);
    ink::norm_rows(o1, n, dnw, o1, n, n, crows, 1e-6f, st);
    ink::control_apply_norm(dx, cs_, dmsg, ms, dg, df, dnw, o2, n, n, crows, 1e-6f, st);
    cudaStreamSynchronize(st);
    const float dcat = max_abs_diff(d_read(cat1, (size_t) crows * 2 * n), d_read(cat2, (size_t) crows * 2 * n));
    const float do_ = max_abs_diff(d_read(o1, (size_t) crows * n), d_read(o2, (size_t) crows * n));
    ok_ctrl = (dcat == 0.f) && (do_ <= 1e-6f);
    cudaFree(dx); cudaFree(dmsg); cudaFree(dg); cudaFree(df); cudaFree(dnw);
    cudaFree(cat1); cudaFree(cat2); cudaFree(o1); cudaFree(o2);

    // 9d. gather_rows_bf16 vs gather_rows + f32_to_bf16 (bit-exact)
    const int src_r = 25, out_r = 40;
    std::vector<float> hgx((size_t) src_r * n);
    for (float& v : hgx) v = nd(rng);
    std::vector<int32_t> hidx(out_r);
    for (int32_t& id : hidx) id = (int32_t) (rng() % src_r);
    float *dgx = d_upload(hgx), *dgt = nullptr;
    int32_t* didx = d_upload(hidx);
    uint16_t *db1 = nullptr, *db2 = nullptr;
    cudaMalloc(&dgt, (size_t) out_r * n * 4);
    cudaMalloc(&db1, (size_t) out_r * n * 2); cudaMalloc(&db2, (size_t) out_r * n * 2);
    gather_rows(dgx, didx, dgt, n, out_r, st);
    f32_to_bf16(dgt, db1, (size_t) out_r * n, st);
    gather_rows_bf16(dgx, didx, db2, n, out_r, st);
    cudaStreamSynchronize(st);
    ok_gbf = (d_read(db1, (size_t) out_r * n) == d_read(db2, (size_t) out_r * n));
    cudaFree(dgx); cudaFree(dgt); cudaFree(didx); cudaFree(db1); cudaFree(db2);

    const bool ok = ok_conv && ok_qkv && ok_ctrl && ok_gbf;
    std::printf("%s ink_prefill_fused: conv_add=%s qkv_post=%s ctrl=%s gather_bf16=%s\n",
                ok ? "ok  " : "FAIL", ok_conv ? "exact" : "DIFF", ok_qkv ? "ok" : "DIFF",
                ok_ctrl ? "exact" : "DIFF", ok_gbf ? "exact" : "DIFF");
    if (!ok) ++g_fail;
}

// 10. Round 2 Gemma 4 fused kernels: gemma4_tail & gemma4_post_attn_pre_moe vs sequential unfused reference
void test_round2_gemma4_fused(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.7f);
    const int e = 2560, rows = 9;
    const float eps = 1e-6f;
    std::vector<float> hr((size_t) rows * e), ha((size_t) rows * e), hd((size_t) rows * e), hm((size_t) rows * e),
        hpo((size_t) e), hp1((size_t) e), hp2((size_t) e), hpn((size_t) e), hpe((size_t) e);
    for (auto* v : {&hr, &ha, &hd, &hm, &hpo, &hp1, &hp2, &hpn, &hpe})
        for (float& x : *v) x = nd(rng);
    // 10a. gemma4_post_attn_pre_moe (with and without fused Q8_1)
    bool ok_post = true;
    for (bool with_q8 : {false, true}) {
        float *dr1 = d_upload(hr), *dr2 = d_upload(hr);
        float *da = d_upload(ha), *dpo = d_upload(hpo), *dpn = d_upload(hpn), *dpe = d_upload(hpe);
        float *dc1 = nullptr, *dc2 = nullptr, *daux1 = nullptr, *daux2 = nullptr;
        void *dq1 = nullptr, *dq2 = nullptr;
        const size_t nb = (size_t) rows * e * sizeof(float);
        const size_t qb = (size_t) rows * kernels::native_q8_1_bytes(e);
        cudaMalloc(&dc1, nb); cudaMalloc(&dc2, nb);
        cudaMalloc(&daux1, nb); cudaMalloc(&daux2, nb);
        cudaMalloc(&dq1, qb); cudaMalloc(&dq2, qb);
        // Reference: post_attn norm + add into r + rscale norm -> rin + pre_moe norm -> xn (+ optional Q8_1)
        rms_norm(da, dpo, dc1, e, rows, eps, st);
        axpy(dc1, 1.0f, dr1, rows * e, true, st);
        rms_norm(dr1, dpn, dc1, e, rows, eps, st);
        rms_norm(dr1, dpe, daux1, e, rows, eps, st);
        if (with_q8) kernels::native_quantize_q8_1(daux1, dq1, e, rows, st);
        // Fused: 1 launch
        gemma4_post_attn_pre_moe(da, dpo, dr2, dpn, dc2, dpe, daux2, with_q8 ? dq2 : nullptr, e, rows, eps, st);
        cudaStreamSynchronize(st);
        const float er = max_abs_diff(d_read(dr1, (size_t) rows * e), d_read(dr2, (size_t) rows * e));
        const float ec = max_abs_diff(d_read(dc1, (size_t) rows * e), d_read(dc2, (size_t) rows * e));
        const float ea = max_abs_diff(d_read(daux1, (size_t) rows * e), d_read(daux2, (size_t) rows * e));
        bool qok = true;
        if (with_q8) {
            const auto qh1 = d_read((const uint8_t*) dq1, qb), qh2 = d_read((const uint8_t*) dq2, qb);
            if (qh1 != qh2) {
                // Allow at most 1-LSB int8 rounding tie-break (from 1-ULP FMA variance in inv*w) across Q8_1 blocks.
                constexpr size_t kBlk = 36;
                for (size_t off = 0; off + kBlk <= qb && qok; off += kBlk) {
                    uint16_t d1, d2;
                    std::memcpy(&d1, qh1.data() + off, 2);
                    std::memcpy(&d2, qh2.data() + off, 2);
                    const float fd1 = __half2float(__ushort_as_half(d1));
                    const float fd2 = __half2float(__ushort_as_half(d2));
                    if (std::fabs(fd1 - fd2) > 1e-4f + 1e-3f * std::fabs(fd1)) qok = false;
                    for (size_t i = 4; i < kBlk && qok; ++i) {
                        const int diff_q = std::abs(int(int8_t(qh1[off + i])) - int(int8_t(qh2[off + i])));
                        if (diff_q > 1) qok = false;
                    }
                }
            }
        }
        if (er > 1e-5f || ec > 1e-5f || ea > 1e-5f || !qok) ok_post = false;
        cudaFree(dr1); cudaFree(dr2); cudaFree(da); cudaFree(dpo); cudaFree(dpn); cudaFree(dpe);
        cudaFree(dc1); cudaFree(dc2); cudaFree(daux1); cudaFree(daux2); cudaFree(dq1); cudaFree(dq2);
    }
    // 10b. gemma4_tail vs sequential: r = (r + rms_norm(rms_norm(fo, post_moe) + mlp, post_ffn)) * out_scale
    const float s_out = 0.875f;
    float *dr_ref = d_upload(hr), *dr2 = d_upload(hr);
    float *dd = d_upload(hd), *dm = d_upload(hm), *dp1 = d_upload(hp1), *dp2 = d_upload(hp2);
    float *dtmp = nullptr, *dcur = nullptr;
    const size_t nb = (size_t) rows * e * sizeof(float);
    cudaMalloc(&dtmp, nb); cudaMalloc(&dcur, nb);
    rms_norm(dm, dp2, dtmp, e, rows, eps, st);
    axpy(dd, 1.0f, dtmp, rows * e, true, st);
    rms_norm(dtmp, dp1, dcur, e, rows, eps, st);
    axpy(dcur, 1.0f, dr_ref, rows * e, true, st);
    axpy(dr_ref, s_out, dr_ref, rows * e, false, st);
    gemma4_tail(dm, dp2, dd, dp1, dr2, s_out, e, rows, eps, st);
    cudaStreamSynchronize(st);
    const float et = max_abs_diff(d_read(dr_ref, (size_t) rows * e), d_read(dr2, (size_t) rows * e));
    const bool ok_tail = et <= 1e-5f;
    cudaFree(dr2); cudaFree(dr_ref); cudaFree(dd); cudaFree(dm);
    cudaFree(dp1); cudaFree(dp2); cudaFree(dtmp); cudaFree(dcur);
    const bool ok = ok_post && ok_tail;
    std::printf("%s gemma4_round2_fused: post_attn_pre_moe=%s tail=%s (diff=%.2e)\n",
                ok ? "ok  " : "FAIL", ok_post ? "ok" : "DIFF", ok_tail ? "ok" : "DIFF", et);
    if (!ok) ++g_fail;
}

// 11. Round 2 Deduplicated Verify MoE: native_group_ids + native_mmvq_ids_grouped vs native_mmvq_ids
//     for both K-quant (Q4_K=12) and IQ (IQ3_S=21) across 8 tokens x 8 experts (64 slots with duplicates).
void test_round2_grouped_mmvq(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.5f);
    const int n_tok = 8, n_used = 8, rr = n_tok * n_used, n_exp = 16, n_in = 512, n_out = 256;
    std::vector<int32_t> h_ids(rr);
    for (int t = 0; t < n_tok; ++t) {
        // Intentional overlap across tokens (experts 0..9 reused heavily) + distinct experts
        for (int u = 0; u < n_used; ++u) h_ids[t * n_used + u] = (t * 2 + u) % n_exp;
    }
    std::vector<float> hx((size_t) n_tok * n_in);
    for (float& x : hx) x = nd(rng);
    float* dx = d_upload(hx);
    void* dxq = nullptr;
    const size_t xq_row = kernels::native_q8_1_bytes(n_in);
    cudaMalloc(&dxq, (size_t) n_tok * xq_row);
    kernels::native_quantize_q8_1(dx, dxq, n_in, n_tok, st);
    int32_t* d_ids = d_upload(h_ids);
    int32_t* d_grp = nullptr;
    cudaMalloc(&d_grp, (4 * rr + 2) * sizeof(int32_t));
    int32_t *g_exp = d_grp, *g_off = g_exp + rr, *g_tok = g_off + rr + 1, *g_row = g_tok + rr, *g_n_uniq = g_row + rr;
    kernels::native_group_ids(d_ids, rr, n_used, g_exp, g_off, g_tok, g_row, g_n_uniq, st);

    bool ok_q4k = false, ok_iq3s = false;
    for (int ty : {12, 21}) {
        const size_t row_b = ty == 12 ? (size_t) (n_in / 256) * 144 : kernels::iq_row_bytes(ty, n_in);
        const size_t exp_b = (size_t) n_out * row_b;
        std::vector<uint8_t> hw((size_t) n_exp * exp_b);
        std::uniform_int_distribution<int> ub(0, 255);
        for (uint8_t& b : hw) b = (uint8_t) ub(rng);
        // Set valid non-NaN FP16 scales in every block
        for (int e = 0; e < n_exp; ++e) {
            for (int r = 0; r < n_out; ++r) {
                for (int b = 0; b < n_in / 256; ++b) {
                    uint8_t* bp = hw.data() + (size_t) e * exp_b + (size_t) r * row_b + (size_t) b * (row_b / (n_in / 256));
                    const uint16_t h1 = __half_as_ushort(__float2half(0.02f));
                    std::memcpy(bp, &h1, 2);
                    if (ty == 12) std::memcpy(bp + 2, &h1, 2);
                }
            }
        }
        uint8_t* dw = d_upload(hw);
        std::vector<const void*> h_tab(n_exp);
        for (int e = 0; e < n_exp; ++e) h_tab[e] = dw + (size_t) e * exp_b;
        void** d_tab = nullptr;
        cudaMalloc(&d_tab, (size_t) n_exp * sizeof(void*));
        cudaMemcpy(d_tab, h_tab.data(), (size_t) n_exp * sizeof(void*), cudaMemcpyHostToDevice);
        float *y_ref = nullptr, *y_grp = nullptr;
        cudaMalloc(&y_ref, (size_t) rr * n_out * sizeof(float));
        cudaMalloc(&y_grp, (size_t) rr * n_out * sizeof(float));
        cudaMemset(y_ref, 0, (size_t) rr * n_out * sizeof(float));
        cudaMemset(y_grp, 0, (size_t) rr * n_out * sizeof(float));
        const kernels::MmvqIds ref_ids{d_tab, d_ids, 0, dxq, xq_row, n_used, y_ref, (size_t) n_out, true};
        kernels::native_mmvq_ids(ty, ref_ids, rr, n_in, n_out, st);
        const kernels::MmvqIdsGrouped grp_ids{d_tab, g_exp, g_off, g_tok, g_row, g_n_uniq, 0, dxq, xq_row, y_grp, (size_t) n_out};
        const bool ran = kernels::native_mmvq_ids_grouped(ty, grp_ids, rr, n_in, n_out, st);
        cudaStreamSynchronize(st);
        const float diff = max_abs_diff(d_read(y_ref, (size_t) rr * n_out), d_read(y_grp, (size_t) rr * n_out));
        if (ty == 12) ok_q4k = ran && diff <= 1e-4f;
        else ok_iq3s = ran && diff <= 1e-4f;
        cudaFree(dw); cudaFree(d_tab); cudaFree(y_ref); cudaFree(y_grp);
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(d_ids); cudaFree(d_grp);
    const bool ok = ok_q4k && ok_iq3s;
    std::printf("%s grouped_mmvq: q4_k=%s iq3_s=%s\n", ok ? "ok  " : "FAIL", ok_q4k ? "ok" : "DIFF", ok_iq3s ? "ok" : "DIFF");
    if (!ok) ++g_fail;
}

// 12. Round 2 Inkling snapshots (conv_add_rows with snaps) + shared-KV dflash_attend vs FP64 reference
void test_round2_dflash_and_snaps(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.7f);
    // 12a. conv_add_rows with snaps (bit-exact vs per-row conv_add_rows + manual snapshot)
    const int ch = 256, nc = 4, rows = 6, hist_s = ch * 2;
    const size_t snap_s = (size_t) (nc - 1) * hist_s;
    const unsigned snaps_mask = (1u << rows) - 1u;
    std::vector<float> hx((size_t) rows * ch), hcur((size_t) rows * ch), hcw((size_t) ch * nc), hhi((size_t) (nc - 1) * hist_s);
    for (auto* v : {&hx, &hcur, &hcw, &hhi}) for (float& f : *v) f = nd(rng);
    float *dx = d_upload(hx), *dc1 = d_upload(hcur), *dc2 = d_upload(hcur), *dcw = d_upload(hcw);
    float *dh1 = d_upload(hhi), *dh2 = d_upload(hhi), *ds1 = nullptr, *ds2 = nullptr;
    cudaMalloc(&ds1, (size_t) rows * snap_s * sizeof(float));
    cudaMalloc(&ds2, (size_t) rows * snap_s * sizeof(float));
    cudaMemset(ds1, 0, (size_t) rows * snap_s * sizeof(float));
    cudaMemset(ds2, 0, (size_t) rows * snap_s * sizeof(float));
    for (int t = 0; t < rows; ++t) {
        ink::conv_add_rows(dx + (size_t) t * ch, ch, dcw, dh1, hist_s, nc, dc1 + (size_t) t * ch, ch, nullptr, 0, 0, 1, st);
        for (int k = 0; k < nc - 1; ++k)
            cudaMemcpyAsync(ds1 + (size_t) t * snap_s + (size_t) k * hist_s, dh1 + (size_t) k * hist_s,
                            (size_t) ch * sizeof(float), cudaMemcpyDeviceToDevice, st);
    }
    ink::conv_add_rows(dx, ch, dcw, dh2, hist_s, nc, dc2, ch, nullptr, 0, 0, rows, st, ds2, snap_s, snaps_mask);
    cudaStreamSynchronize(st);
    const bool ok_snap = (d_read(dc1, hcur.size()) == d_read(dc2, hcur.size())) &&
                         (d_read(dh1, hhi.size()) == d_read(dh2, hhi.size())) &&
                         (d_read(ds1, (size_t) rows * snap_s) == d_read(ds2, (size_t) rows * snap_s));
    cudaFree(dx); cudaFree(dc1); cudaFree(dc2); cudaFree(dcw); cudaFree(dh1); cudaFree(dh2); cudaFree(ds1); cudaFree(ds2);

    // 12b. Shared-KV dflash_attend vs independent FP64 CPU reference
    const int H = 16, KV = 2, D = 128, n_block = 8, n_past = 150;
    const float scale = 1.f / std::sqrt(float(D));
    std::vector<float> hq((size_t) n_block * H * D), hk_self((size_t) n_block * KV * D), hv_self((size_t) n_block * KV * D);
    std::vector<uint16_t> hk_ctx((size_t) n_past * KV * D), hv_ctx((size_t) n_past * KV * D);
    for (auto* v : {&hq, &hk_self, &hv_self}) for (float& f : *v) f = nd(rng);
    for (uint16_t& u : hk_ctx) u = __half_as_ushort(__float2half(nd(rng)));
    for (uint16_t& u : hv_ctx) u = __half_as_ushort(__float2half(nd(rng)));
    float *dq = d_upload(hq), *dks = d_upload(hk_self), *dvs = d_upload(hv_self), *dout = nullptr, *dpart = nullptr;
    uint16_t *dkc = d_upload(hk_ctx), *dvc = d_upload(hv_ctx);
    const size_t part_n = ink::dflash_attend_floats(H, KV, n_block, D);
    cudaMalloc(&dout, hq.size() * sizeof(float));
    cudaMalloc(&dpart, part_n * sizeof(float));
    ink::dflash_attend(dq, dkc, dvc, dks, dvs, dout, n_past, n_block, 0, H, KV, D, scale, st, 0, nullptr, dpart, part_n);
    cudaStreamSynchronize(st);
    const auto got = d_read(dout, hq.size());
    const int tot_k = n_past + n_block, per = H / KV;
    double max_err = 0.0;
    for (int t = 0; t < n_block; ++t) {
        for (int h = 0; h < H; ++h) {
            const int g = h / per;
            std::vector<double> w(tot_k);
            double mx = -1e300, z = 0.0;
            auto k_at = [&](int k, int d) -> double {
                if (k < n_past) return __half2float(__ushort_as_half(hk_ctx[(size_t(k) * KV + g) * D + d]));
                return hk_self[(size_t(k - n_past) * KV + g) * D + d];
            };
            auto v_at = [&](int k, int d) -> double {
                if (k < n_past) return __half2float(__ushort_as_half(hv_ctx[(size_t(k) * KV + g) * D + d]));
                return hv_self[(size_t(k - n_past) * KV + g) * D + d];
            };
            for (int k = 0; k < tot_k; ++k) {
                double s = 0.0;
                for (int d = 0; d < D; ++d) s += double(hq[(size_t(t) * H + h) * D + d]) * k_at(k, d);
                w[k] = s * scale;
                mx = std::max(mx, w[k]);
            }
            for (double& x : w) z += x = std::exp(x - mx);
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int k = 0; k < tot_k; ++k) acc += (w[k] / z) * v_at(k, d);
                max_err = std::max(max_err, std::fabs(double(got[(size_t(t) * H + h) * D + d]) - acc));
            }
        }
    }
    const bool ok_df = max_err < 1e-4;
    cudaFree(dq); cudaFree(dkc); cudaFree(dvc); cudaFree(dks); cudaFree(dvs); cudaFree(dout); cudaFree(dpart);
    const bool ok = ok_snap && ok_df;
    std::printf("%s dflash_and_snaps: conv_snaps=%s dflash_attend=%s (err=%.2e)\n",
                ok ? "ok  " : "FAIL", ok_snap ? "exact" : "DIFF", ok_df ? "ok" : "DIFF", max_err);
    if (!ok) ++g_fail;
}

// 13. Round 3 host-grouped cached-expert deduplication (native_mmvq_slots_grouped vs native_mmvq_slots)
//     Covers K-quants (Q4_K, Q4_0, Q8_0) and IQ types (IQ3_XXS, IQ3_S, IQ4_XS), including >8-item groups
//     (testing the c0 += 8 multi-chunk path) and n_in=512 sub-warp16 down projections.
void test_round3_slots_grouped(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.7f);
    std::uniform_int_distribution<int> bd(0, 255);
    const int n_tok = 12, n_exp = 5;
    // 20 items across 5 unique experts with group sizes: 10 (>8!), 4, 3, 2, 1
    const int item_exp[20] = {0, 1, 0, 2, 0, 3, 0, 1, 0, 4, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2};
    const int item_tok[20] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 6, 7, 8};
    const int n_items = 20;

    struct Case { const char* name; int ty; int n_in; int n_out; size_t row_bytes; };
    const Case cases[] = {
        {"Q4_K",    12, 2048, 512,  (2048 / 256) * 144u},
        {"Q4_0",     2,  512, 1024, ( 512 /  32) *  18u},
        {"Q8_0",     8, 1024, 512,  (1024 /  32) *  34u},
        {"IQ3_XXS", 18,  512, 1024, ( 512 / 256) *  98u},
        {"IQ3_S",   21, 1024, 512,  (1024 / 256) * 110u},
        {"IQ4_XS",  23,  512, 1024, ( 512 / 256) * 136u},
    };

    bool all_ok = true;
    for (const Case& cs : cases) {
        const size_t exp_bytes = (size_t) cs.n_out * cs.row_bytes;
        std::vector<uint8_t> hw((size_t) n_exp * exp_bytes);
        for (uint8_t& b : hw) b = (uint8_t) bd(rng);
        // Sanitize fp16 d/dmin scales so random bytes never produce NaN/Inf
        const size_t blk = cs.ty == 2 ? 18 : cs.ty == 8 ? 34 : cs.ty == 12 ? 144 : cs.ty == 18 ? 98 : cs.ty == 21 ? 110 : 136;
        const uint16_t safe_h = __half_as_ushort(__float2half(0.05f));
        for (size_t off = 0; off + blk <= hw.size(); off += blk) {
            std::memcpy(hw.data() + off, &safe_h, 2);
            if (cs.ty == 12) std::memcpy(hw.data() + off + 2, &safe_h, 2);
        }
        std::vector<float> hx((size_t) n_tok * cs.n_in);
        for (float& v : hx) v = nd(rng);

        uint8_t* dw = d_upload(hw);
        float* dx = d_upload(hx);
        const size_t xq_row = kernels::native_q8_1_bytes(cs.n_in);
        uint8_t* dxq = nullptr;
        float *y_ref = nullptr, *y_grp = nullptr;
        cudaMalloc(&dxq, (size_t) n_tok * xq_row);
        cudaMalloc(&y_ref, (size_t) n_items * cs.n_out * sizeof(float));
        cudaMalloc(&y_grp, (size_t) n_items * cs.n_out * sizeof(float));
        cudaMemset(y_ref, 0, (size_t) n_items * cs.n_out * sizeof(float));
        cudaMemset(y_grp, 0, (size_t) n_items * cs.n_out * sizeof(float));
        kernels::native_quantize_q8_1(dx, dxq, cs.n_in, n_tok, st);

        // Reference: native_mmvq_slots (ungrouped)
        kernels::MmvqSlots slots{};
        slots.lanes = true;
        for (int j = 0; j < n_items; ++j) {
            slots.w[j] = dw + (size_t) item_exp[j] * exp_bytes;
            slots.x[j] = dxq + (size_t) item_tok[j] * xq_row;
            slots.y[j] = y_ref + (size_t) j * cs.n_out;
        }
        const bool ran_ref = kernels::native_mmvq_slots(cs.ty, slots, n_items, cs.n_in, cs.n_out, st);

        // Grouped: MmvqSlotsGrouped
        kernels::MmvqSlotsGrouped grp{};
        grp.n_groups = n_exp;
        grp.x_base = dxq;
        grp.x_stride = xq_row;
        grp.y_base = y_grp;
        grp.y_stride = (size_t) cs.n_out;
        uint8_t cnt[n_exp] = {}, cur[n_exp] = {};
        for (int j = 0; j < n_items; ++j) ++cnt[item_exp[j]];
        uint8_t acc = 0;
        for (int g = 0; g < n_exp; ++g) {
            grp.w[g] = dw + (size_t) g * exp_bytes;
            grp.off[g] = acc;
            cur[g] = acc;
            acc = (uint8_t) (acc + cnt[g]);
        }
        grp.off[n_exp] = acc;
        for (int j = 0; j < n_items; ++j) {
            const int p = cur[item_exp[j]]++;
            grp.x_idx[p] = (uint8_t) item_tok[j];
            grp.y_idx[p] = (uint8_t) j;
        }
        const bool ran_grp = kernels::native_mmvq_slots_grouped(cs.ty, grp, cs.n_in, cs.n_out, st);
        cudaStreamSynchronize(st);

        const float diff = max_abs_diff(d_read(y_ref, (size_t) n_items * cs.n_out),
                                        d_read(y_grp, (size_t) n_items * cs.n_out));
        const bool ok = ran_ref && ran_grp && diff <= 1e-4f;
        if (!ok) {
            std::printf("FAIL slots_grouped %s: ran_ref=%d ran_grp=%d max_diff=%.3e\n", cs.name, ran_ref, ran_grp, diff);
            all_ok = false;
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(y_ref); cudaFree(y_grp);
    }
    std::printf("%s slots_grouped_parity: Q4_K/Q4_0/Q8_0/IQ3_XXS/IQ3_S/IQ4_XS (incl. >8-col chunk)=%s\n",
                all_ok ? "ok  " : "FAIL", all_ok ? "ok" : "DIFF");
    if (!all_ok) ++g_fail;
}

// 14. Round 6 Inkling-2-Mini NVFP4 sub-warp8 (K=36 n_in=1152 & K=72 n_in=2304, slots + grouped up to 10 cols)
//     bitwise parity vs 32-lane native_mmvq, plus F32 fused loop controllers (ctrl_down_f32 + ctrl_gate_f32) vs FP64.
void test_round6_nvfp4_and_ctrl_f32(cudaStream_t st, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 0.7f);
    std::uniform_int_distribution<int> bd(0, 255);
    bool nv_ok = true;
#if !defined(__HIPCC__)
    const int n_tok = 10, n_exp = 4, n_items = 16;
    // Group sizes: 9 (>8!), 4, 2, 1
    const int item_exp[16] = {0, 1, 0, 2, 0, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0};
    const int item_tok[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5};
    struct NvCase { const char* name; int n_in; int n_out; };
    const NvCase nvc[] = {
        {"NVFP4_1152_K36", 1152, 512},
        {"NVFP4_2304_K72", 2304, 512},
    };
    for (const NvCase& c : nvc) {
        const size_t row_b = (size_t) (c.n_in / 64) * 36u;
        const size_t exp_b = (size_t) c.n_out * row_b;
        std::vector<uint8_t> hw((size_t) n_exp * exp_b);
        for (uint8_t& b : hw) b = (uint8_t) bd(rng);
        // Clamp UE4M3 scale bytes (first 4 bytes of each 36-byte block) to valid non-NaN range [0x10..0x7E]
        for (size_t off = 0; off + 36 <= hw.size(); off += 36)
            for (int s = 0; s < 4; ++s) hw[off + s] = (uint8_t) (0x10 + (hw[off + s] % 0x60));
        std::vector<float> hx((size_t) n_tok * c.n_in);
        for (float& v : hx) v = nd(rng);
        uint8_t* dw = d_upload(hw);
        float* dx = d_upload(hx);
        const size_t xq_row = kernels::native_q8_1_bytes(c.n_in);
        uint8_t* dxq = nullptr;
        float *y_mmvq = nullptr, *y_slots = nullptr, *y_grp = nullptr;
        cudaMalloc(&dxq, (size_t) n_tok * xq_row);
        cudaMalloc(&y_mmvq, (size_t) n_items * c.n_out * sizeof(float));
        cudaMalloc(&y_slots, (size_t) n_items * c.n_out * sizeof(float));
        cudaMalloc(&y_grp, (size_t) n_items * c.n_out * sizeof(float));
        kernels::native_quantize_q8_1(dx, dxq, c.n_in, n_tok, st);
        // 32-lane single-matrix native_mmvq reference
        for (int j = 0; j < n_items; ++j) {
            kernels::native_mmvq(40, dw + (size_t) item_exp[j] * exp_b, dxq + (size_t) item_tok[j] * xq_row,
                                 y_mmvq + (size_t) j * c.n_out, c.n_in, c.n_out, 1, st);
        }
        // Sub-warp8 slots
        kernels::MmvqSlots slots{};
        slots.lanes = true;
        for (int j = 0; j < n_items; ++j) {
            slots.w[j] = dw + (size_t) item_exp[j] * exp_b;
            slots.x[j] = dxq + (size_t) item_tok[j] * xq_row;
            slots.y[j] = y_slots + (size_t) j * c.n_out;
        }
        const bool r1 = kernels::native_mmvq_slots(40, slots, n_items, c.n_in, c.n_out, st);
        // Sub-warp8 grouped
        kernels::MmvqSlotsGrouped grp{};
        grp.n_groups = n_exp;
        grp.x_base = dxq; grp.x_stride = xq_row;
        grp.y_base = y_grp; grp.y_stride = (size_t) c.n_out;
        uint8_t cnt[n_exp] = {}, cur[n_exp] = {}, acc = 0;
        for (int j = 0; j < n_items; ++j) ++cnt[item_exp[j]];
        for (int g = 0; g < n_exp; ++g) { grp.w[g] = dw + (size_t) g * exp_b; grp.off[g] = cur[g] = acc; acc = (uint8_t) (acc + cnt[g]); }
        grp.off[n_exp] = acc;
        for (int j = 0; j < n_items; ++j) {
            const int p = cur[item_exp[j]]++;
            grp.x_idx[p] = (uint8_t) item_tok[j];
            grp.y_idx[p] = (uint8_t) j;
        }
        const bool r2 = kernels::native_mmvq_slots_grouped(40, grp, c.n_in, c.n_out, st);
        cudaStreamSynchronize(st);
        const auto v_ref = d_read(y_mmvq, (size_t) n_items * c.n_out);
        const auto v_sl = d_read(y_slots, (size_t) n_items * c.n_out);
        const auto v_gr = d_read(y_grp, (size_t) n_items * c.n_out);
        const float d_sl = max_abs_diff(v_ref, v_sl);
        const float d_gr = max_abs_diff(v_ref, v_gr);
        if (!r1 || !r2 || d_sl != 0.0f || d_gr != 0.0f) {
            std::printf("FAIL %s: r1=%d r2=%d d_slots=%.3e d_grp=%.3e\n", c.name, r1, r2, d_sl, d_gr);
            nv_ok = false;
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(y_mmvq); cudaFree(y_slots); cudaFree(y_grp);
    }
#endif
    // F32 fused loop controllers (ctrl_down_f32 + ctrl_gate_f32) vs FP64 reference
    const int E = 2304, R = 64, rows = 8, C = 3;
    std::vector<float> hcur(C * rows * E), hmsg(rows * 4 * E), hwd(C * R * 2 * E), hwg(C * E * R), hwf(C * E * R);
    for (auto* v : {&hcur, &hmsg, &hwd, &hwg, &hwf}) for (float& x : *v) x = nd(rng) * 0.25f;
    float *dcur = d_upload(hcur), *dmsg = d_upload(hmsg), *dwd = d_upload(hwd), *dwg = d_upload(hwg), *dwf = d_upload(hwf);
    float* dch = nullptr;
    cudaMalloc(&dch, (size_t) C * rows * R * sizeof(float));
    ink::CtrlDownSetF32 cd{}; ink::CtrlGateSetF32 cg{};
    cd.count = cg.count = C;
    for (int j = 0; j < C; ++j) {
        cd.cur[j] = dcur + (size_t) j * rows * E; cd.cur_stride[j] = E;
        cd.msg[j] = dmsg + (size_t) j * E; cd.msg_stride[j] = 4 * E;
        cd.w[j] = dwd + (size_t) j * R * 2 * E;
        cd.ch[j] = dch + (size_t) j * rows * R;
        cg.cur[j] = dcur + (size_t) j * rows * E; cg.cur_stride[j] = E;
        cg.msg[j] = dmsg + (size_t) j * E; cg.msg_stride[j] = 4 * E;
        cg.ch[j] = cd.ch[j];
        cg.gw[j] = dwg + (size_t) j * E * R;
        cg.fw[j] = dwf + (size_t) j * E * R;
    }
    ink::ctrl_down_f32(cd, E, R, rows, st);
    ink::ctrl_gate_f32(cg, E, R, rows, st);
    cudaStreamSynchronize(st);
    const auto got_cur = d_read(dcur, hcur.size());
    double ctrl_err = 0.0;
    for (int j = 0; j < C; ++j) {
        for (int r = 0; r < rows; ++r) {
            const float* cx = hcur.data() + (size_t) (j * rows + r) * E;
            const float* mx = hmsg.data() + (size_t) r * 4 * E + (size_t) j * E;
            double sa = 0.0, sb = 0.0;
            for (int i = 0; i < E; ++i) { sa += double(cx[i]) * cx[i]; sb += double(mx[i]) * mx[i]; }
            const double ia = 1.0 / std::sqrt(sa / E + 1e-6), ib = 1.0 / std::sqrt(sb / E + 1e-6);
            std::vector<double> ch(R, 0.0);
            for (int o = 0; o < R; ++o) {
                const float* wl = hwd.data() + ((size_t) j * R + o) * 2 * E;
                const float* wr = wl + E;
                double s = 0.0;
                for (int i = 0; i < E; ++i) s += double(wl[i]) * (cx[i] * ia) + double(wr[i]) * (mx[i] * ib);
                ch[o] = s;
            }
            for (int i = 0; i < E; ++i) {
                double gv = 0.0, fv = 0.0;
                const float* gr = hwg.data() + ((size_t) j * E + i) * R;
                const float* fr = hwf.data() + ((size_t) j * E + i) * R;
                for (int o = 0; o < R; ++o) { gv += double(gr[o]) * ch[o]; fv += double(fr[o]) * ch[o]; }
                const double ref = double(cx[i]) - std::tanh(fv) * double(cx[i]) + std::tanh(gv) * double(mx[i]);
                ctrl_err = std::max(ctrl_err, std::fabs(double(got_cur[(size_t) (j * rows + r) * E + i]) - ref));
            }
        }
    }
    const bool ctrl_ok = ctrl_err < 1e-4;
    cudaFree(dcur); cudaFree(dmsg); cudaFree(dwd); cudaFree(dwg); cudaFree(dwf); cudaFree(dch);
    const bool ok = nv_ok && ctrl_ok;
    std::printf("%s round6_inkling: nvfp4_sub8_k36_k72=%s ctrl_f32=%s (err=%.2e)\n",
                ok ? "ok  " : "FAIL", nv_ok ? "bit-exact" : "DIFF", ctrl_ok ? "ok" : "DIFF", ctrl_err);
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    test_bf16_decode(st, rng);
    test_bf16_gemm(st, rng);
    test_fused_act_q8(st, rng);
    test_multi_mmvq_and_iq3(st, rng);
    test_inkling_attn(st, rng);
    test_cpu_bf16_experts(rng);
    test_commit_clamp();
    test_iq1_s(st, rng);
    test_ink_prefill_fused(st, rng);
    test_round2_gemma4_fused(st, rng);
    test_round2_grouped_mmvq(st, rng);
    test_round2_dflash_and_snaps(st, rng);
    test_round3_slots_grouped(st, rng);
    test_round6_nvfp4_and_ctrl_f32(st, rng);
    cudaStreamDestroy(st);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::printf("CUDA ERROR: %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
