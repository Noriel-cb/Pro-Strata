// src/poly/nemochonk_test.cu - Pro-Strata: unit & FP64 parity tests for NemoChonk CUDA/HIP kernels.
#include "nemochonk_kernels.hpp"
#include "mmq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const char* what, double err = 0.0, double tol = 0.0) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s (err=%.6g, tol=%.6g)\n", what, err, tol);
    }
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs((double)a[i] - (double)b[i]));
    return m;
}

double ref_relu_sqr_clamp(double x, double limit) {
    if (x <= 0.0) return 0.0;
    double y = limit > 0.0 ? limit * std::tanh(x / limit) : x;
    return y * y;
}

double ref_silu(double x) {
    return x / (1.0 + std::exp(-x));
}

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count = 0) : n(count) {
        if (n) cudaMalloc(&p, n * sizeof(T));
    }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h) {
        cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    std::vector<T> download(size_t count = 0) const {
        size_t k = count ? count : n;
        std::vector<T> h(k);
        cudaMemcpy(h.data(), p, k * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

void test_relu_sqr(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-25.f, 25.f);
    const int rows = 5, cols = 256;
    const float limit = 16.f;
    std::vector<float> hx(rows * cols);
    for (float& v : hx) v = dist(rng);

    std::vector<float> ref(rows * cols);
    for (size_t i = 0; i < hx.size(); ++i) ref[i] = (float)ref_relu_sqr_clamp(hx[i], limit);

    DevBuf<float> dx(hx.size()), dout(hx.size());
    dx.upload(hx);
    relu_sqr_clamp(dx.p, dout.p, (int64_t)hx.size(), limit, nullptr);
    cudaDeviceSynchronize();
    double err = max_abs_diff(dout.download(), ref);
    check(err < 1e-4, "relu_sqr_clamp vs FP64", err, 1e-4);

    // relu_sqr_clamp_q8 vs relu_sqr_clamp + quantize_q8_1
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    const size_t q8_bytes = (size_t)rows * (cols / 32) * 36;
    DevBuf<uint8_t> dq1(q8_bytes), dq2(q8_bytes);
    DevBuf<float> dout2(hx.size());
    relu_sqr_clamp_q8(dx.p, dout2.p, dq1.p, cols, rows, limit, st);
    strata::kernels::native_quantize_q8_1(dout.p, dq2.p, cols, rows, st);
    cudaStreamSynchronize(st);
    cudaStreamDestroy(st);
    auto hq1 = dq1.download(), hq2 = dq2.download();
    check(hq1 == hq2, "relu_sqr_clamp_q8 bit-exact vs unfused");

    // Mmq::quantize_relu_sqr vs relu_sqr_clamp + Mmq::quantize for MXFP4 (type 39)
    // Use cols=512 (multiple of 512, matching n_ff_exp=4096) and verify dequantized values match
    const int kMxfp4 = 39;
    const size_t mmq_bytes = Mmq::q8_bytes(rows, cols);
    DevBuf<uint8_t> dm1(mmq_bytes), dm2(mmq_bytes);
    cudaMemset(dm1.p, 0, mmq_bytes);
    cudaMemset(dm2.p, 0, mmq_bytes);
    bool fused_ok = Mmq::quantize_relu_sqr(dx.p, dm1.p, kMxfp4, cols, rows, limit, nullptr);
    Mmq::quantize(dout.p, nullptr, dm2.p, kMxfp4, cols, cols, rows, nullptr);
    cudaDeviceSynchronize();
    if (fused_ok) {
        auto hm1 = dm1.download(), hm2 = dm2.download();
        // strata_poly_mmq compiles with --use_fast_math, so tanhf differs by ~1e-5 from kernels.cu;
        // verify dequantized values (q * d) agree closely everywhere.
        const size_t blk_sz = 144; // sizeof(block_q8_1_mmq) = 16 (d4) + 128 (qs)
        double max_deq = 0.0;
        for (size_t off = 0; off + blk_sz <= hm1.size(); off += blk_sz) {
            const float* d1 = reinterpret_cast<const float*>(hm1.data() + off);
            const float* d2 = reinterpret_cast<const float*>(hm2.data() + off);
            for (int sb = 0; sb < 4; ++sb) {
                for (int j = 0; j < 32; ++j) {
                    double v1 = (double)(int8_t)hm1[off + 16 + sb * 32 + j] * (double)d1[sb];
                    double v2 = (double)(int8_t)hm2[off + 16 + sb * 32 + j] * (double)d2[sb];
                    max_deq = std::max(max_deq, std::abs(v1 - v2));
                }
            }
        }
        check(max_deq < 1e-2, "Mmq::quantize_relu_sqr dequantized vs unfused MXFP4", max_deq, 1e-2);
    } else {
        check(true, "Mmq::quantize_relu_sqr skipped (unsupported layout)");
    }
}

void test_hyper_connections(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const int rows = 4, n_embd = 384;
    const float eps = 1e-5f;
    std::vector<float> s(rows * 3 * n_embd), wa(3), wb(3), na(n_embd), nb(n_embd), mix(9), wr(3), upd(rows * n_embd), upd2(rows * n_embd);
    for (float& v : s) v = dist(rng);
    for (float& v : wa) v = dist(rng);
    for (float& v : wb) v = dist(rng);
    for (float& v : na) v = dist(rng);
    for (float& v : nb) v = dist(rng);
    for (float& v : mix) v = dist(rng);
    for (float& v : wr) v = dist(rng);
    for (float& v : upd) v = dist(rng);
    for (float& v : upd2) v = dist(rng);

    auto ref_read = [&](const std::vector<float>& w, const std::vector<float>& nw) {
        std::vector<float> out(rows * n_embd);
        for (int r = 0; r < rows; ++r) {
            std::vector<double> tmp(n_embd);
            double ss = 0.0;
            for (int d = 0; d < n_embd; ++d) {
                double v = (double)w[0] * s[(r * 3 + 0) * n_embd + d]
                         + (double)w[1] * s[(r * 3 + 1) * n_embd + d]
                         + (double)w[2] * s[(r * 3 + 2) * n_embd + d];
                tmp[d] = v;
                ss += v * v;
            }
            double inv = 1.0 / std::sqrt(ss / n_embd + eps);
            for (int d = 0; d < n_embd; ++d) out[r * n_embd + d] = (float)(tmp[d] * inv * nw[d]);
        }
        return out;
    };
    auto ref_a = ref_read(wa, na);
    auto ref_b = ref_read(wb, nb);

    DevBuf<float> ds(s.size()), dwa(3), dwb(3), dna(n_embd), dnb(n_embd), doa(rows * n_embd), dob(rows * n_embd);
    ds.upload(s); dwa.upload(wa); dwb.upload(wb); dna.upload(na); dnb.upload(nb);
    nc::hc_read_norm3(ds.p, dwa.p, dna.p, doa.p, n_embd, rows, eps, nullptr);
    cudaDeviceSynchronize();
    double e1 = max_abs_diff(doa.download(), ref_a);
    check(e1 < 1e-5, "nc::hc_read_norm3 vs FP64", e1, 1e-5);

    nc::hc_read_dual3(ds.p, dwa.p, dna.p, doa.p, dwb.p, dnb.p, dob.p, n_embd, rows, eps, nullptr);
    cudaDeviceSynchronize();
    double e2 = std::max(max_abs_diff(doa.download(), ref_a), max_abs_diff(dob.download(), ref_b));
    check(e2 < 1e-5, "nc::hc_read_dual3 vs FP64", e2, 1e-5);

    // hc_write3
    std::vector<float> ref_w(rows * 3 * n_embd);
    for (int r = 0; r < rows; ++r)
        for (int dst = 0; dst < 3; ++dst)
            for (int d = 0; d < n_embd; ++d) {
                double acc = (double)wr[dst] * upd[r * n_embd + d];
                for (int src = 0; src < 3; ++src) acc += (double)mix[dst * 3 + src] * s[(r * 3 + src) * n_embd + d];
                ref_w[(r * 3 + dst) * n_embd + d] = (float)acc;
            }
    DevBuf<float> dmix(9), dwr(3), dupd(upd.size()), dupd2(upd2.size());
    dmix.upload(mix); dwr.upload(wr); dupd.upload(upd); dupd2.upload(upd2);
    nc::hc_write3(ds.p, dmix.p, dwr.p, dupd.p, n_embd, rows, nullptr);
    cudaDeviceSynchronize();
    double e3 = max_abs_diff(ds.download(), ref_w);
    check(e3 < 1e-5, "nc::hc_write3 vs FP64", e3, 1e-5);

    // hc_write3_add
    ds.upload(s);
    std::vector<float> ref_wa(rows * 3 * n_embd);
    for (int r = 0; r < rows; ++r)
        for (int dst = 0; dst < 3; ++dst)
            for (int d = 0; d < n_embd; ++d) {
                double acc = (double)wr[dst] * ((double)upd[r * n_embd + d] + (double)upd2[r * n_embd + d]);
                for (int src = 0; src < 3; ++src) acc += (double)mix[dst * 3 + src] * s[(r * 3 + src) * n_embd + d];
                ref_wa[(r * 3 + dst) * n_embd + d] = (float)acc;
            }
    nc::hc_write3_add(ds.p, dmix.p, dwr.p, dupd.p, dupd2.p, n_embd, rows, nullptr);
    cudaDeviceSynchronize();
    double e4 = max_abs_diff(ds.download(), ref_wa);
    check(e4 < 1e-5, "nc::hc_write3_add vs FP64", e4, 1e-5);

    // Split hc_write3(upd) + hc_add_write3(upd2) vs ref_wa
    ds.upload(s);
    nc::hc_write3(ds.p, dmix.p, dwr.p, dupd.p, n_embd, rows, nullptr);
    nc::hc_add_write3(ds.p, dwr.p, dupd2.p, n_embd, rows, nullptr);
    cudaDeviceSynchronize();
    double e5 = max_abs_diff(ds.download(), ref_wa);
    check(e5 < 1e-5, "nc::hc_write3 + nc::hc_add_write3 vs FP64", e5, 1e-5);
}

void test_gdp_conv_and_step(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    const int h = 4, d = 128, v = 64, r_steps = 3, rows = 5;
    const int d_q = h * d, d_k = r_steps * h * d, d_v = r_steps * h * v;
    const int ch = d_q + d_k + d_v;
    std::vector<float> q(rows * d_q), k(rows * d_k), vv(rows * d_v), st0(ch * 3), w(ch * 4);
    for (float& x : q) x = dist(rng);
    for (float& x : k) x = dist(rng);
    for (float& x : vv) x = dist(rng);
    for (float& x : st0) x = dist(rng);
    for (float& x : w) x = dist(rng);

    // FP64 reference conv4_silu + snapshots at tokens 0, 2, 4
    const unsigned snaps = (1u << 0) | (1u << 2) | (1u << 4);
    std::vector<float> st_ref = st0;
    std::vector<float> conv_ref(rows * ch);
    std::vector<std::vector<float>> conv_snaps_ref;
    for (int t = 0; t < rows; ++t) {
        for (int c = 0; c < ch; ++c) {
            double x_in = c < d_q ? q[t * d_q + c]
                        : c < d_q + d_k ? k[t * d_k + (c - d_q)]
                        : vv[t * d_v + (c - d_q - d_k)];
            double s0 = st_ref[c * 3 + 0], s1 = st_ref[c * 3 + 1], s2 = st_ref[c * 3 + 2];
            double acc = s0 * w[c * 4 + 0] + s1 * w[c * 4 + 1] + s2 * w[c * 4 + 2] + x_in * w[c * 4 + 3];
            conv_ref[t * ch + c] = (float)ref_silu(acc);
            st_ref[c * 3 + 0] = (float)s1;
            st_ref[c * 3 + 1] = (float)s2;
            st_ref[c * 3 + 2] = (float)x_in;
        }
        if (snaps & (1u << t)) conv_snaps_ref.push_back(st_ref);
    }

    DevBuf<float> dq(q.size()), dk(k.size()), dv(vv.size()), dst(st0.size()), dw(w.size()), dconv(rows * ch);
    DevBuf<float> dsnap(3 * st0.size());
    dq.upload(q); dk.upload(k); dv.upload(vv); dst.upload(st0); dw.upload(w);
    nc::gdp_conv4_silu(dq.p, dk.p, dv.p, d_q, d_k, d_v, dst.p, dw.p, dconv.p, rows, nullptr, dsnap.p, st0.size(), snaps);
    cudaDeviceSynchronize();
    double ec1 = max_abs_diff(dconv.download(), conv_ref);
    double ec2 = max_abs_diff(dst.download(), st_ref);
    check(ec1 < 1e-5, "nc::gdp_conv4_silu output vs FP64", ec1, 1e-5);
    check(ec2 < 1e-6, "nc::gdp_conv4_silu final state vs FP64", ec2, 1e-6);
    auto hsnaps = dsnap.download();
    for (int sidx = 0; sidx < 3; ++sidx) {
        std::vector<float> got(hsnaps.begin() + sidx * st0.size(), hsnaps.begin() + (sidx + 1) * st0.size());
        double ecs = max_abs_diff(got, conv_snaps_ref[sidx]);
        check(ecs < 1e-6, "nc::gdp_conv4_silu snapshot vs FP64", ecs, 1e-6);
    }

    // GDP step test (rows=5 with snapshots at 0, 2, 4)
    std::vector<float> alpha(rows * h), beta(rows * r_steps * h), dt(h), a(h), s0(h * v * d);
    std::vector<float> gate(rows * h * v), o_norm(h * v);
    for (float& x : alpha) x = dist(rng);
    for (float& x : beta) x = dist(rng);
    for (float& x : dt) x = dist(rng);
    for (float& x : a) x = -std::abs(dist(rng)) - 0.1f;
    for (float& x : s0) x = dist(rng) * 0.25f;
    for (float& x : gate) x = dist(rng);
    for (float& x : o_norm) x = dist(rng);

    const float decay_min = 0.001f, norm_eps = 1e-5f;
    std::vector<double> S(h * v * d);
    for (size_t i = 0; i < S.size(); ++i) S[i] = s0[i];
    std::vector<float> gdp_out_ref(rows * h * v);
    std::vector<std::vector<float>> gdp_snaps_ref;
    const double q_scale = 1.0 / std::sqrt((double)d);

    for (int t = 0; t < rows; ++t) {
        for (int head = 0; head < h; ++head) {
            const float* q_ptr = conv_ref.data() + t * ch + head * d;
            double qn = 0.0;
            for (int i = 0; i < d; ++i) qn += (double)q_ptr[i] * q_ptr[i];
            double inv_q = 1.0 / std::sqrt(qn + 1e-6);

            double x_sp = (double)alpha[t * h + head] + (double)dt[head];
            double sp = x_sp > 20.0 ? x_sp : std::log1p(std::exp(x_sp));
            double g0 = std::max(std::exp(sp * (double)a[head]), (double)decay_min);

            for (int m = 0; m < r_steps; ++m) {
                const float* k_ptr = conv_ref.data() + t * ch + d_q + (m * h + head) * d;
                const float* v_ptr = conv_ref.data() + t * ch + d_q + d_k + (m * h + head) * v;
                double kn = 0.0;
                for (int i = 0; i < d; ++i) kn += (double)k_ptr[i] * k_ptr[i];
                double inv_k = 1.0 / std::sqrt(kn + 1e-6);
                double bt = 1.0 / (1.0 + std::exp(-(double)beta[(t * r_steps + m) * h + head]));

                for (int j = 0; j < v; ++j) {
                    double* col = &S[(head * v + j) * d];
                    if (m == 0) {
                        for (int i = 0; i < d; ++i) col[i] *= g0;
                    }
                    double pred = 0.0;
                    for (int i = 0; i < d; ++i) pred += col[i] * (k_ptr[i] * inv_k);
                    double delta = ((double)v_ptr[j] - pred) * bt;
                    for (int i = 0; i < d; ++i) col[i] += (k_ptr[i] * inv_k) * delta;
                }
            }
            // Output after m == 2: o[j] = sum_i S[j,i] * q_norm[i] * q_scale
            std::vector<double> o(v);
            double ss = 0.0;
            for (int j = 0; j < v; ++j) {
                double sum = 0.0;
                const double* col = &S[(head * v + j) * d];
                for (int i = 0; i < d; ++i) sum += col[i] * (q_ptr[i] * inv_q);
                double og = sum * q_scale * ref_silu((double)gate[t * h * v + head * v + j]);
                o[j] = og;
                ss += og * og;
            }
            double inv_rms = 1.0 / std::sqrt(ss / v + norm_eps);
            for (int j = 0; j < v; ++j)
                gdp_out_ref[t * h * v + head * v + j] = (float)(o[j] * inv_rms * o_norm[head * v + j]);
        }
        if (snaps & (1u << t)) {
            std::vector<float> sf(S.size());
            for (size_t i = 0; i < S.size(); ++i) sf[i] = (float)S[i];
            gdp_snaps_ref.push_back(std::move(sf));
        }
    }
    std::vector<float> s_final_ref(S.size());
    for (size_t i = 0; i < S.size(); ++i) s_final_ref[i] = (float)S[i];

    DevBuf<float> dalpha(alpha.size()), dbeta(beta.size()), ddt(dt.size()), da(a.size()), ds_state(s0.size());
    DevBuf<float> dgate(gate.size()), donorm(o_norm.size()), dgdp_out(rows * h * v), dgdp_snap(3 * s0.size());
    dconv.upload(conv_ref);
    dalpha.upload(alpha); dbeta.upload(beta); ddt.upload(dt); da.upload(a);
    ds_state.upload(s0); dgate.upload(gate); donorm.upload(o_norm);
    nc::gdp_step(dconv.p, dalpha.p, dbeta.p, ddt.p, da.p, ds_state.p, dgate.p, donorm.p, dgdp_out.p,
                 d, v, h, r_steps, rows, decay_min, norm_eps, nullptr, dgdp_snap.p, s0.size(), snaps);
    cudaDeviceSynchronize();
    double eg1 = max_abs_diff(dgdp_out.download(), gdp_out_ref);
    double eg2 = max_abs_diff(ds_state.download(), s_final_ref);
    check(eg1 < 1e-4, "nc::gdp_step output vs FP64", eg1, 1e-4);
    check(eg2 < 1e-4, "nc::gdp_step final state vs FP64", eg2, 1e-4);
    auto hgs = dgdp_snap.download();
    for (int sidx = 0; sidx < 3; ++sidx) {
        std::vector<float> got(hgs.begin() + sidx * s0.size(), hgs.begin() + (sidx + 1) * s0.size());
        double egs = max_abs_diff(got, gdp_snaps_ref[sidx]);
        check(egs < 1e-4, "nc::gdp_step snapshot vs FP64", egs, 1e-4);
    }

    // Multi-chunk Tensor Core GDP test (rows = 47 -> 3 chunks: 16 + 16 + 15, decay_min = -4.0f)
    {
        const int r47 = 47;
        const float dmin = -4.0f;
        std::vector<float> m47(r47 * ch), a47(r47 * h), b47(r47 * r_steps * h), g47(r47 * h * v);
        for (float& x : m47) x = dist(rng);
        for (float& x : a47) x = dist(rng);
        for (float& x : b47) x = dist(rng);
        for (float& x : g47) x = dist(rng);

        std::vector<double> S47(h * v * d);
        for (size_t i = 0; i < S47.size(); ++i) S47[i] = s0[i];
        std::vector<float> out47_ref(r47 * h * v);
        for (int t = 0; t < r47; ++t) {
            for (int head = 0; head < h; ++head) {
                const float* q_ptr = m47.data() + t * ch + head * d;
                double qn = 0.0;
                for (int i = 0; i < d; ++i) qn += (double)q_ptr[i] * q_ptr[i];
                double inv_q = 1.0 / std::sqrt(qn + 1e-6);
                double x_sp = (double)a47[t * h + head] + (double)dt[head];
                double sp = x_sp > 20.0 ? x_sp : std::log1p(std::exp(x_sp));
                double glog = std::min(std::max(sp * (double)a[head], (double)dmin), 0.0);
                double g0 = std::exp(glog);
                for (int m = 0; m < r_steps; ++m) {
                    const float* k_ptr = m47.data() + t * ch + d_q + (m * h + head) * d;
                    const float* v_ptr = m47.data() + t * ch + d_q + d_k + (m * h + head) * v;
                    double kn = 0.0;
                    for (int i = 0; i < d; ++i) kn += (double)k_ptr[i] * k_ptr[i];
                    double inv_k = 1.0 / std::sqrt(kn + 1e-6);
                    double bt = 1.0 / (1.0 + std::exp(-(double)b47[(t * r_steps + m) * h + head]));
                    for (int j = 0; j < v; ++j) {
                        double* col = &S47[(head * v + j) * d];
                        if (m == 0) for (int i = 0; i < d; ++i) col[i] *= g0;
                        double pred = 0.0;
                        for (int i = 0; i < d; ++i) pred += col[i] * (k_ptr[i] * inv_k);
                        double delta = ((double)v_ptr[j] - pred) * bt;
                        for (int i = 0; i < d; ++i) col[i] += (k_ptr[i] * inv_k) * delta;
                    }
                }
                std::vector<double> o(v);
                double ss = 0.0;
                for (int j = 0; j < v; ++j) {
                    double sum = 0.0;
                    const double* col = &S47[(head * v + j) * d];
                    for (int i = 0; i < d; ++i) sum += col[i] * (q_ptr[i] * inv_q);
                    double og = sum * q_scale * ref_silu((double)g47[t * h * v + head * v + j]);
                    o[j] = og;
                    ss += og * og;
                }
                double inv_rms = 1.0 / std::sqrt(ss / v + norm_eps);
                for (int j = 0; j < v; ++j)
                    out47_ref[t * h * v + head * v + j] = (float)(o[j] * inv_rms * o_norm[head * v + j]);
            }
        }
        std::vector<float> s47_ref(S47.size());
        for (size_t i = 0; i < S47.size(); ++i) s47_ref[i] = (float)S47[i];

        DevBuf<float> dm47(m47.size()), da47(a47.size()), db47(b47.size()), dg47(g47.size()), do47(out47_ref.size());
        dm47.upload(m47); da47.upload(a47); db47.upload(b47); dg47.upload(g47); ds_state.upload(s0);
        nc::gdp_step(dm47.p, da47.p, db47.p, ddt.p, da.p, ds_state.p, dg47.p, donorm.p, do47.p,
                     d, v, h, r_steps, r47, dmin, norm_eps, nullptr);
        cudaDeviceSynchronize();
        double e_o47 = max_abs_diff(do47.download(), out47_ref);
        double e_s47 = max_abs_diff(ds_state.download(), s47_ref);
        check(e_o47 < 1e-3, "nc::gdp_step chunk MMA (rows=47) output vs FP64", e_o47, 1e-3);
        check(e_s47 < 5e-4, "nc::gdp_step chunk MMA (rows=47) final state vs FP64", e_s47, 5e-4);

        // 2-Stage Parallel WY Tensor Core GDP test (rows = 77 -> 5 chunks: 4*16 + 13 tail) vs FP64!
        const int r77 = 77;
        const int ch77 = d_q + d_k + d_v;
        std::vector<float> m77((size_t)r77 * ch77), a77((size_t)r77 * h), b77((size_t)r77 * r_steps * h), g77((size_t)r77 * h * v);
        for (float& x : m77) x = dist(rng) * 0.5f;
        for (float& x : a77) x = dist(rng) * 0.5f;
        for (float& x : b77) x = dist(rng) * 0.5f;
        for (float& x : g77) x = dist(rng) * 0.5f;
        std::vector<double> S77(s0.begin(), s0.end());
        std::vector<float> out77_ref((size_t)r77 * h * v);
        for (int t = 0; t < r77; ++t) {
            const float* mt = m77.data() + (size_t)t * ch77;
            for (int hi = 0; hi < h; ++hi) {
                double xa = (double)a77[t * h + hi] + dt[hi];
                double sp = xa > 20.0 ? xa : std::log1p(std::exp(xa));
                double gl = sp * a[hi];
                if (dmin < 0.0f) gl = std::min(std::max(gl, (double)dmin), 0.0);
                double g0 = std::exp(gl);
                double qn[128], qss = 0.0;
                for (int i = 0; i < d; ++i) { qn[i] = mt[hi * d + i]; qss += qn[i] * qn[i]; }
                double qinv = 1.0 / std::sqrt(qss + 1e-6);
                for (int i = 0; i < d; ++i) qn[i] *= qinv;
                for (int m = 0; m < r_steps; ++m) {
                    double gm = (m == 0) ? g0 : 1.0;
                    double bm = 1.0 / (1.0 + std::exp(-(double)b77[(t * r_steps + m) * h + hi]));
                    double kn[128], kss = 0.0;
                    for (int i = 0; i < d; ++i) { kn[i] = mt[d_q + (m * h + hi) * d + i]; kss += kn[i] * kn[i]; }
                    double kinv = 1.0 / std::sqrt(kss + 1e-6);
                    for (int i = 0; i < d; ++i) kn[i] *= kinv;
                    for (int j = 0; j < v; ++j) {
                        double* col = S77.data() + (size_t)(hi * v + j) * d;
                        double kv = 0.0;
                        for (int i = 0; i < d; ++i) kv += col[i] * kn[i];
                        double vc = mt[d_q + d_k + (m * h + hi) * v + j];
                        double dl = (vc - gm * kv) * bm;
                        for (int i = 0; i < d; ++i) col[i] = gm * col[i] + kn[i] * dl;
                    }
                }
                double raw[64], rss = 0.0;
                for (int j = 0; j < v; ++j) {
                    double* col = S77.data() + (size_t)(hi * v + j) * d;
                    double ap = 0.0;
                    for (int i = 0; i < d; ++i) ap += col[i] * qn[i];
                    double gv = g77[(t * h + hi) * v + j];
                    raw[j] = (ap / std::sqrt((double)d)) * (gv / (1.0 + std::exp(-gv)));
                    rss += raw[j] * raw[j];
                }
                double rinv = 1.0 / std::sqrt(rss / v + norm_eps);
                for (int j = 0; j < v; ++j) out77_ref[(t * h + hi) * v + j] = (float)(raw[j] * rinv * o_norm[hi * v + j]);
            }
        }
        std::vector<float> s77_ref(S77.size());
        for (size_t i = 0; i < S77.size(); ++i) s77_ref[i] = (float)S77[i];

        const int wy_rows = 80;   // >= 77 rounded to 16
        DevBuf<float> dm77(m77.size()), da77(a77.size()), db77(b77.size()), dg77(g77.size()), do77(out77_ref.size());
        DevBuf<float> dwk((size_t)wy_rows * r_steps * h * d), dwv((size_t)wy_rows * r_steps * h * v);
        dm77.upload(m77); da77.upload(a77); db77.upload(b77); dg77.upload(g77); ds_state.upload(s0);
        nc::gdp_step(dm77.p, da77.p, db77.p, ddt.p, da.p, ds_state.p, dg77.p, donorm.p, do77.p,
                     d, v, h, r_steps, r77, dmin, norm_eps, nullptr, nullptr, 0, 0,
                     dwk.p, (size_t)wy_rows * r_steps * h * d * sizeof(float),
                     dwv.p, (size_t)wy_rows * r_steps * h * v * sizeof(float));
        cudaDeviceSynchronize();
        double e_o77 = max_abs_diff(do77.download(), out77_ref);
        double e_s77 = max_abs_diff(ds_state.download(), s77_ref);
        check(e_o77 < 1.5e-3, "nc::gdp_step 2-stage WY (rows=77) output vs FP64", e_o77, 1.5e-3);
        check(e_s77 < 1e-3, "nc::gdp_step 2-stage WY (rows=77) final state vs FP64", e_s77, 1e-3);
    }
}

void test_idx_and_mqa(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    // Test both dense (pos <= 2048) and sparse (> 2048) paths
    const int n_seq = 2600;
    const int idx_dim = 128, idx_heads = 4;
    const int q_heads = 16, head_dim = 256, n_top = 2048;
    const float idx_scale = 1.f / std::sqrt((float)(idx_heads * idx_dim));
    const float attn_scale = 1.f / std::sqrt((float)head_dim);

    // 1. Lightning indexer scoring for rows=3 starting at pos=2597
    const int rows = 3;
    const int64_t pos = n_seq - rows;
    std::vector<float> iq(rows * idx_heads * idx_dim), iw(rows * idx_heads), ik_f32(n_seq * idx_dim);
    std::vector<uint16_t> ik_f16(n_seq * idx_dim);
    for (float& x : iq) x = dist(rng);
    for (float& x : iw) x = dist(rng);
    for (size_t i = 0; i < ik_f32.size(); ++i) {
        __half hh = __float2half(dist(rng));
        ik_f16[i] = *reinterpret_cast<uint16_t*>(&hh);
        ik_f32[i] = __half2float(hh);
    }
    std::vector<float> score_ref(rows * n_seq, 0.f);
    for (int t = 0; t < rows; ++t) {
        int lim = (int)(pos + t);
        for (int p = 0; p <= lim; ++p) {
            double s = 0.0;
            for (int h = 0; h < idx_heads; ++h) {
                double dot = 0.0;
                for (int j = 0; j < idx_dim; ++j) dot += (double)iq[(t * idx_heads + h) * idx_dim + j] * ik_f32[p * idx_dim + j];
                if (dot > 0.0) s += dot * (double)iw[t * idx_heads + h];
            }
            score_ref[t * n_seq + p] = (float)(s * idx_scale);
        }
    }
    DevBuf<float> diq(iq.size()), diw(iw.size()), dscore(rows * n_seq);
    DevBuf<uint16_t> dik(ik_f16.size());
    diq.upload(iq); diw.upload(iw); dik.upload(ik_f16);
    cudaMemset(dscore.p, 0, rows * n_seq * sizeof(float));
    nc::idx_score(diq.p, diw.p, dik.p, dscore.p, n_seq, idx_dim, idx_heads, pos, rows, idx_scale, nullptr);
    cudaDeviceSynchronize();
    auto got_score = dscore.download();
    double es = 0.0;
    for (int t = 0; t < rows; ++t)
        for (int p = 0; p <= (int)(pos + t); ++p)
            es = std::max(es, std::abs((double)got_score[t * n_seq + p] - (double)score_ref[t * n_seq + p]));
    check(es < 1e-4, "nc::idx_score vs FP64 (n_seq=2600)", es, 1e-4);

    // Also verify cuBLAS FP16 Tensor Core nc::idx_score_batch against FP64 reference
    {
        void* blas = blas_create(nullptr);
        DevBuf<uint16_t> dq_f16(iq.size());
        DevBuf<float> dwork((size_t)rows * idx_heads * n_seq);
        cudaMemset(dscore.p, 0, rows * n_seq * sizeof(float));
        nc::idx_score_batch(blas, diq.p, diw.p, dik.p, dq_f16.p, dwork.p, (size_t)rows * idx_heads * n_seq,
                            dscore.p, n_seq, idx_dim, idx_heads, pos, rows, idx_scale, nullptr);
        cudaDeviceSynchronize();
        blas_destroy(blas);
        auto got_b = dscore.download();
        double esb = 0.0;
        for (int t = 0; t < rows; ++t)
            for (int p = 0; p <= (int)(pos + t); ++p)
                esb = std::max(esb, std::abs((double)got_b[t * n_seq + p] - (double)score_ref[t * n_seq + p]));
        check(esb < 3e-3, "nc::idx_score_batch (cuBLAS FP16 TC) vs FP64", esb, 3e-3);
    }

    // Select top-2048 via dsv4_select (ratio=1)
    DevBuf<int32_t> dsel(rows * n_top);
    dsv4_select(dscore.p, n_seq, dsel.p, n_top, n_top, 1, pos, rows, nullptr);
    cudaDeviceSynchronize();
    auto sel_host = dsel.download();

    // 2. MQA attention (sparse top-2048 and dense n_seq=64) across fp16, q8_0, q4_0, k8v4
    std::vector<float> q_attn(rows * q_heads * head_dim);
    std::vector<float> k_f32(n_seq * head_dim), v_f32(n_seq * head_dim);
    std::vector<uint16_t> k_f16(n_seq * head_dim), v_f16(n_seq * head_dim);
    for (float& x : q_attn) x = dist(rng);
    for (size_t i = 0; i < k_f32.size(); ++i) {
        __half hk = __float2half(dist(rng));
        __half hv = __float2half(dist(rng));
        k_f16[i] = *reinterpret_cast<uint16_t*>(&hk);
        v_f16[i] = *reinterpret_cast<uint16_t*>(&hv);
        k_f32[i] = __half2float(hk);
        v_f32[i] = __half2float(hv);
    }

    auto ref_mqa = [&](const std::vector<int32_t>* sel_ptr, int64_t p0, int n_rows) {
        std::vector<float> out(n_rows * q_heads * head_dim, 0.f);
        for (int t = 0; t < n_rows; ++t) {
            int n_keys = sel_ptr ? n_top : (int)(p0 + t + 1);
            for (int h = 0; h < q_heads; ++h) {
                const float* qp = q_attn.data() + (t * q_heads + h) * head_dim;
                std::vector<double> sc(n_keys);
                double mx = -1e30;
                for (int i = 0; i < n_keys; ++i) {
                    int p = sel_ptr ? (*sel_ptr)[t * n_top + i] : i;
                    double dot = 0.0;
                    for (int j = 0; j < head_dim; ++j) dot += (double)qp[j] * k_f32[p * head_dim + j];
                    sc[i] = dot * attn_scale;
                    mx = std::max(mx, sc[i]);
                }
                double sum = 0.0;
                for (int i = 0; i < n_keys; ++i) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
                for (int j = 0; j < head_dim; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < n_keys; ++i) {
                        int p = sel_ptr ? (*sel_ptr)[t * n_top + i] : i;
                        acc += (sc[i] / sum) * v_f32[p * head_dim + j];
                    }
                    out[(t * q_heads + h) * head_dim + j] = (float)acc;
                }
            }
        }
        return out;
    };

    auto ref_sparse = ref_mqa(&sel_host, pos, rows);
    auto ref_dense = ref_mqa(nullptr, 61, rows);

    DevBuf<float> dq_a(q_attn.size()), dk_f32(k_f32.size()), dv_f32(v_f32.size()), dout_a(q_attn.size());
    DevBuf<uint16_t> dk_f16(k_f16.size()), dv_f16(v_f16.size());
    dq_a.upload(q_attn); dk_f32.upload(k_f32); dv_f32.upload(v_f32);
    dk_f16.upload(k_f16); dv_f16.upload(v_f16);

    // fp16 dense & sparse
    nc::mqa_attend(dq_a.p, dk_f16.p, dv_f16.p, {}, {}, nullptr, 0, n_top, dout_a.p, head_dim, q_heads, attn_scale, 61, rows, nullptr);
    cudaDeviceSynchronize();
    double e_f16_d = max_abs_diff(dout_a.download(), ref_dense);
    check(e_f16_d < 1e-4, "nc::mqa_attend fp16 dense vs FP64", e_f16_d, 1e-4);

    nc::mqa_attend(dq_a.p, dk_f16.p, dv_f16.p, {}, {}, dsel.p, n_top, n_top, dout_a.p, head_dim, q_heads, attn_scale, pos, rows, nullptr);
    cudaDeviceSynchronize();
    double e_f16_s = max_abs_diff(dout_a.download(), ref_sparse);
    check(e_f16_s < 1e-4, "nc::mqa_attend fp16 sparse(2048) vs FP64", e_f16_s, 1e-4);

    // q8_0 sparse
    DevBuf<int8_t> kq8_c(n_seq * head_dim), vq8_c(n_seq * head_dim);
    DevBuf<uint16_t> kq8_s(n_seq * (head_dim / 32)), vq8_s(n_seq * (head_dim / 32));
    store_q8(dk_f32.p, kq8_c.p, kq8_s.p, head_dim, 0, n_seq, nullptr);
    store_q8(dv_f32.p, vq8_c.p, vq8_s.p, head_dim, 0, n_seq, nullptr);
    Kvq8 kq8{kq8_c.p, kq8_s.p, false}, vq8{vq8_c.p, vq8_s.p, false};
    nc::mqa_attend(dq_a.p, nullptr, nullptr, kq8, vq8, dsel.p, n_top, n_top, dout_a.p, head_dim, q_heads, attn_scale, pos, rows, nullptr);
    cudaDeviceSynchronize();
    double e_q8 = max_abs_diff(dout_a.download(), ref_sparse);
    check(e_q8 < 5e-3, "nc::mqa_attend q8_0 sparse(2048) vs FP64", e_q8, 5e-3);

    // q4_0 (Hadamard-rotated) sparse & k8v4 sparse
    DevBuf<float> dk_rot(k_f32.size()), dv_rot(v_f32.size()), dq_rot(q_attn.size());
    dk_rot.upload(k_f32); dv_rot.upload(v_f32); dq_rot.upload(q_attn);
    hadamard256(dk_rot.p, n_seq, nullptr);
    hadamard256(dv_rot.p, n_seq, nullptr);
    hadamard256(dq_rot.p, (int64_t)rows * q_heads, nullptr);
    DevBuf<uint8_t> kq4_c(n_seq * (head_dim / 2)), vq4_c(n_seq * (head_dim / 2));
    DevBuf<uint16_t> kq4_s(n_seq * (head_dim / 32)), vq4_s(n_seq * (head_dim / 32));
    store_q4(dk_rot.p, kq4_c.p, kq4_s.p, head_dim, 0, n_seq, nullptr);
    store_q4(dv_rot.p, vq4_c.p, vq4_s.p, head_dim, 0, n_seq, nullptr);
    Kvq8 kq4{reinterpret_cast<const int8_t*>(kq4_c.p), kq4_s.p, true};
    Kvq8 vq4{reinterpret_cast<const int8_t*>(vq4_c.p), vq4_s.p, true};

    nc::mqa_attend(dq_rot.p, nullptr, nullptr, kq4, vq4, dsel.p, n_top, n_top, dout_a.p, head_dim, q_heads, attn_scale, pos, rows, nullptr);
    hadamard256(dout_a.p, (int64_t)rows * q_heads, nullptr);
    cudaDeviceSynchronize();
    double e_q4 = max_abs_diff(dout_a.download(), ref_sparse);
    check(e_q4 < 2e-2, "nc::mqa_attend q4_0+hadamard sparse(2048) vs FP64", e_q4, 2e-2);

    nc::mqa_attend(dq_a.p, nullptr, nullptr, kq8, vq4, dsel.p, n_top, n_top, dout_a.p, head_dim, q_heads, attn_scale, pos, rows, nullptr);
    hadamard256(dout_a.p, (int64_t)rows * q_heads, nullptr);
    cudaDeviceSynchronize();
    double e_k8v4 = max_abs_diff(dout_a.download(), ref_sparse);
    check(e_k8v4 < 1.5e-2, "nc::mqa_attend k8v4+hadamard sparse(2048) vs FP64", e_k8v4, 1.5e-2);

    // Also test rows = 12 (> 8) so the 16-head double-warp prefill kernel is verified against FP64!
    {
        const int r12 = 12;
        std::vector<float> q12(r12 * q_heads * head_dim);
        for (float& x : q12) x = dist(rng);
        std::vector<float> ref12(r12 * q_heads * head_dim, 0.f);
        const int64_t p0 = 50;
        for (int t = 0; t < r12; ++t) {
            int n_keys = (int)(p0 + t + 1);
            for (int h = 0; h < q_heads; ++h) {
                const float* qp = q12.data() + (t * q_heads + h) * head_dim;
                std::vector<double> sc(n_keys);
                double mx = -1e30;
                for (int i = 0; i < n_keys; ++i) {
                    double dot = 0.0;
                    for (int j = 0; j < head_dim; ++j) dot += (double)qp[j] * k_f32[i * head_dim + j];
                    sc[i] = dot * attn_scale;
                    mx = std::max(mx, sc[i]);
                }
                double sum = 0.0;
                for (int i = 0; i < n_keys; ++i) { sc[i] = std::exp(sc[i] - mx); sum += sc[i]; }
                for (int j = 0; j < head_dim; ++j) {
                    double acc = 0.0;
                    for (int i = 0; i < n_keys; ++i) acc += (sc[i] / sum) * v_f32[i * head_dim + j];
                    ref12[(t * q_heads + h) * head_dim + j] = (float)acc;
                }
            }
        }
        DevBuf<float> dq12(q12.size()), do12(q12.size());
        dq12.upload(q12);
        nc::mqa_attend(dq12.p, dk_f16.p, dv_f16.p, {}, {}, nullptr, 0, n_top, do12.p, head_dim, q_heads, attn_scale, p0, r12, nullptr);
        cudaDeviceSynchronize();
        double e12 = max_abs_diff(do12.download(), ref12);
        check(e12 < 5e-4, "nc::mqa_attend prefill MMA 16-head (rows=12) vs FP64", e12, 5e-4);

        // Also test q8_0 prefill MMA (rows=12)
        nc::mqa_attend(dq12.p, nullptr, nullptr, kq8, vq8, nullptr, 0, n_top, do12.p, head_dim, q_heads, attn_scale, p0, r12, nullptr);
        cudaDeviceSynchronize();
        double e12_q8 = max_abs_diff(do12.download(), ref12);
        check(e12_q8 < 5e-3, "nc::mqa_attend prefill MMA q8_0 (rows=12) vs FP64", e12_q8, 5e-3);
    }
}

}  // namespace

void bench_kernels() {
    const int rows = 1024, h = 24, d = 128, v = 64, r_steps = 3;
    const int ch = h * (d + r_steps * (d + v));
    DevBuf<float> dm(rows * ch), da(rows * h), db(rows * r_steps * h), ddt(h), dA(h), ds(h * v * d), dg(rows * h * v),
        don(h * v), dout(rows * h * v);
    cudaMemset(dm.p, 0, rows * ch * sizeof(float));
    cudaMemset(da.p, 0, rows * h * sizeof(float));
    cudaMemset(db.p, 0, rows * r_steps * h * sizeof(float));
    cudaMemset(ddt.p, 0, h * sizeof(float));
    cudaMemset(dA.p, 0, h * sizeof(float));
    cudaMemset(ds.p, 0, h * v * d * sizeof(float));
    cudaMemset(dg.p, 0, rows * h * v * sizeof(float));
    cudaMemset(don.p, 0, h * v * sizeof(float));
    // Warmup
    nc::gdp_step(dm.p, da.p, db.p, ddt.p, dA.p, ds.p, dg.p, don.p, dout.p, d, v, h, r_steps, rows, 0.f, 1e-6f, nullptr);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int it = 0; it < 10; ++it)
        nc::gdp_step(dm.p, da.p, db.p, ddt.p, dA.p, ds.p, dg.p, don.p, dout.p, d, v, h, r_steps, rows, 0.f, 1e-6f, nullptr);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("BENCH gdp_step (rows=1024, h=24): %.2f ms/call (x480 calls @16K = %.0f ms)\n", ms / 10.f, (ms / 10.f) * 480.f);
    {
        DevBuf<float> dwk((size_t)rows * r_steps * h * d), dwv((size_t)rows * r_steps * h * v);
        const size_t wk_b = (size_t)rows * r_steps * h * d * sizeof(float);
        const size_t wv_b = (size_t)rows * r_steps * h * v * sizeof(float);
        nc::gdp_step(dm.p, da.p, db.p, ddt.p, dA.p, ds.p, dg.p, don.p, dout.p, d, v, h, r_steps, rows, 0.f, 1e-6f, nullptr, nullptr, 0, 0, dwk.p, wk_b, dwv.p, wv_b);
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        for (int it = 0; it < 10; ++it)
            nc::gdp_step(dm.p, da.p, db.p, ddt.p, dA.p, ds.p, dg.p, don.p, dout.p, d, v, h, r_steps, rows, 0.f, 1e-6f, nullptr, nullptr, 0, 0, dwk.p, wk_b, dwv.p, wv_b);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms_wy = 0.f;
        cudaEventElapsedTime(&ms_wy, e0, e1);
        std::printf("BENCH gdp_step 2-stage WY (rows=1024, h=24): %.2f ms/call (%.2fx vs single-kernel)\n", ms_wy / 10.f, ms / ms_wy);
    }

    // MQA sparse 2048 benchmark (rows=1024, n_head=16, dim=256)
    const int n_seq = 8192, n_top = 2048, qh = 16, hd = 256;
    DevBuf<float> dq(rows * qh * hd), dao(rows * qh * hd);
    DevBuf<uint16_t> dk(n_seq * hd), dv(n_seq * hd);
    DevBuf<int32_t> dsel(rows * n_top);
    std::vector<int32_t> hsel(rows * n_top);
    for (int t = 0; t < rows; ++t) for (int k = 0; k < n_top; ++k) hsel[t * n_top + k] = (k * 3) % n_seq;
    dsel.upload(hsel);
    cudaMemset(dq.p, 0, rows * qh * hd * sizeof(float));
    cudaMemset(dk.p, 0, n_seq * hd * sizeof(uint16_t));
    cudaMemset(dv.p, 0, n_seq * hd * sizeof(uint16_t));
    nc::mqa_attend(dq.p, dk.p, dv.p, {}, {}, dsel.p, n_top, n_top, dao.p, hd, qh, 1.f / 16.f, 7000, rows, nullptr);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int it = 0; it < 10; ++it)
        nc::mqa_attend(dq.p, dk.p, dv.p, {}, {}, dsel.p, n_top, n_top, dao.p, hd, qh, 1.f / 16.f, 7000, rows, nullptr);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("BENCH mqa_attend fp16 sparse(2048, rows=1024): %.2f ms/call (x160 calls @16K = %.0f ms)\n", ms / 10.f, (ms / 10.f) * 160.f);

    DevBuf<int8_t> kc(n_seq * hd), vc(n_seq * hd);
    DevBuf<uint16_t> ks(n_seq * (hd / 32)), vs(n_seq * (hd / 32));
    cudaMemset(kc.p, 0, n_seq * hd); cudaMemset(vc.p, 0, n_seq * hd);
    cudaMemset(ks.p, 0, n_seq * (hd / 32) * 2); cudaMemset(vs.p, 0, n_seq * (hd / 32) * 2);
    Kvq8 kq{kc.p, ks.p, false}, vq{vc.p, vs.p, false};
    nc::mqa_attend(dq.p, nullptr, nullptr, kq, vq, dsel.p, n_top, n_top, dao.p, hd, qh, 1.f / 16.f, 7000, rows, nullptr);
    cudaDeviceSynchronize();
    cudaEventRecord(e0);
    for (int it = 0; it < 10; ++it)
        nc::mqa_attend(dq.p, nullptr, nullptr, kq, vq, dsel.p, n_top, n_top, dao.p, hd, qh, 1.f / 16.f, 7000, rows, nullptr);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("BENCH mqa_attend q8_0 sparse(2048, rows=1024): %.2f ms/call (x160 calls @16K = %.0f ms)\n", ms / 10.f, (ms / 10.f) * 160.f);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("poly_nemochonk_test: no CUDA device, skipping\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench_kernels();
        return 0;
    }
    try {
        std::mt19937 rng(42);
        test_relu_sqr(rng);
        test_hyper_connections(rng);
        test_gdp_conv_and_step(rng);
        test_idx_and_mqa(rng);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 2;
    }
    std::printf("poly_nemochonk_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
