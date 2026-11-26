// src/primo/primo_test.cu - GPU unit and lossless parity tests for strata::primo kernels.
#include "strata/primo/kernels.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void check(bool ok, const char* name) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}

void test_moe_round_accum(int n_embd, int n_tok, int n_used, int n_rounds) {
    std::mt19937 rng(42 + n_embd * 7 + n_tok);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);
    std::uniform_real_distribution<float> uw(0.01f, 0.5f);

    const int total_rows = n_tok * n_used;
    std::vector<float> h_fo_init((size_t) n_tok * n_embd);
    std::vector<float> h_dx_all((size_t) total_rows * n_embd);
    std::vector<float> h_w_all((size_t) total_rows);
    std::vector<int> round_of((size_t) total_rows);
    for (float& v : h_fo_init) v = u(rng);
    for (float& v : h_dx_all) v = u(rng);
    for (float& v : h_w_all) v = uw(rng);
    for (int i = 0; i < total_rows; ++i) {
        // Leave token 1 with zero hits in round 0 to exercise empty-token early exit
        if (i / n_used == 1) round_of[(size_t) i] = n_rounds > 1 ? 1 : 0;
        else round_of[(size_t) i] = i % n_rounds;
    }

    // FP64 reference over all rounds
    std::vector<double> ref((size_t) n_tok * n_embd);
    for (size_t i = 0; i < ref.size(); ++i) ref[i] = (double) h_fo_init[i];
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int r = t * n_used + k;
            const double w = (double) h_w_all[(size_t) r];
            for (int c = 0; c < n_embd; ++c) {
                ref[(size_t) t * n_embd + c] += w * (double) h_dx_all[(size_t) r * n_embd + c];
            }
        }
    }

    float *d_dx = nullptr, *d_fo = nullptr, *d_rw = nullptr;
    int32_t *d_off = nullptr, *d_idx = nullptr;
    ck_cuda(cudaMalloc(&d_dx, h_dx_all.size() * sizeof(float)), "malloc dx");
    ck_cuda(cudaMalloc(&d_fo, h_fo_init.size() * sizeof(float)), "malloc fo");
    ck_cuda(cudaMalloc(&d_off, (size_t) (n_tok + 1) * sizeof(int32_t)), "malloc off");
    ck_cuda(cudaMalloc(&d_idx, (size_t) total_rows * sizeof(int32_t)), "malloc idx");
    ck_cuda(cudaMalloc(&d_rw, (size_t) total_rows * sizeof(float)), "malloc rw");

    std::vector<float> run_out[2];
    for (int rep = 0; rep < 2; ++rep) {
        ck_cuda(cudaMemcpy(d_fo, h_fo_init.data(), h_fo_init.size() * sizeof(float), cudaMemcpyHostToDevice), "init fo");
        for (int rd = 0; rd < n_rounds; ++rd) {
            std::vector<float> rd_dx;
            std::vector<int32_t> off((size_t) n_tok + 1, 0);
            std::vector<int32_t> idx;
            std::vector<float> rw;
            for (int t = 0; t < n_tok; ++t) {
                off[(size_t) t] = (int32_t) idx.size();
                for (int k = 0; k < n_used; ++k) {
                    const int g = t * n_used + k;
                    if (round_of[(size_t) g] != rd) continue;
                    const int local_r = (int) (rd_dx.size() / (size_t) n_embd);
                    rd_dx.insert(rd_dx.end(), h_dx_all.begin() + (ptrdiff_t) g * n_embd,
                                 h_dx_all.begin() + (ptrdiff_t) (g + 1) * n_embd);
                    idx.push_back(local_r);
                    rw.push_back(h_w_all[(size_t) g]);
                }
            }
            off[(size_t) n_tok] = (int32_t) idx.size();
            if (idx.empty()) continue;
            ck_cuda(cudaMemcpy(d_dx, rd_dx.data(), rd_dx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy rd_dx");
            ck_cuda(cudaMemcpy(d_off, off.data(), off.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy off");
            ck_cuda(cudaMemcpy(d_idx, idx.data(), idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy idx");
            ck_cuda(cudaMemcpy(d_rw, rw.data(), rw.size() * sizeof(float), cudaMemcpyHostToDevice), "copy rw");
            strata::primo::moe_round_accum(d_dx, d_off, d_idx, d_rw, d_fo, n_embd, n_tok, nullptr);
        }
        ck_cuda(cudaDeviceSynchronize(), "sync accum");
        run_out[rep].resize(h_fo_init.size());
        ck_cuda(cudaMemcpy(run_out[rep].data(), d_fo, h_fo_init.size() * sizeof(float), cudaMemcpyDeviceToHost), "read fo");
    }

    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs((double) run_out[0][i] - ref[i]));
    }
    const bool det = std::memcmp(run_out[0].data(), run_out[1].data(), run_out[0].size() * sizeof(float)) == 0;
    char label[128];
    std::snprintf(label, sizeof(label), "moe_round_accum(embd=%d tok=%d rounds=%d) max_err=%.3e",
                  n_embd, n_tok, n_rounds, max_err);
    check(max_err < 1e-5, label);
    std::snprintf(label, sizeof(label), "moe_round_accum(embd=%d tok=%d rounds=%d) bitwise deterministic",
                  n_embd, n_tok, n_rounds);
    check(det, label);

    cudaFree(d_dx);
    cudaFree(d_fo);
    cudaFree(d_off);
    cudaFree(d_idx);
    cudaFree(d_rw);
}

void test_fused_add_rmsnorm(int n_embd, int n_rows, bool with_weight) {
    std::mt19937 rng(1337 + n_embd + (with_weight ? 1 : 0));
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    const float eps = 1e-6f;

    std::vector<float> h_res((size_t) n_rows * n_embd);
    std::vector<float> h_del((size_t) n_rows * n_embd);
    std::vector<float> h_w((size_t) n_embd);
    for (float& v : h_res) v = u(rng);
    for (float& v : h_del) v = u(rng);
    for (float& v : h_w) v = u(rng);

    std::vector<double> ref_res((size_t) n_rows * n_embd);
    std::vector<double> ref_out((size_t) n_rows * n_embd);
    for (int r = 0; r < n_rows; ++r) {
        double ss = 0.0;
        for (int c = 0; c < n_embd; ++c) {
            const double v = (double) h_res[(size_t) r * n_embd + c] + (double) h_del[(size_t) r * n_embd + c];
            ref_res[(size_t) r * n_embd + c] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / (double) n_embd + (double) eps);
        for (int c = 0; c < n_embd; ++c) {
            const double w = with_weight ? (double) h_w[(size_t) c] : 1.0;
            ref_out[(size_t) r * n_embd + c] = ref_res[(size_t) r * n_embd + c] * inv * w;
        }
    }

    float *d_res = nullptr, *d_del = nullptr, *d_w = nullptr, *d_out = nullptr;
    ck_cuda(cudaMalloc(&d_res, h_res.size() * sizeof(float)), "malloc res");
    ck_cuda(cudaMalloc(&d_del, h_del.size() * sizeof(float)), "malloc del");
    ck_cuda(cudaMalloc(&d_out, h_res.size() * sizeof(float)), "malloc out");
    if (with_weight) {
        ck_cuda(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc w");
        ck_cuda(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice), "copy w");
    }
    ck_cuda(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice), "copy res");
    ck_cuda(cudaMemcpy(d_del, h_del.data(), h_del.size() * sizeof(float), cudaMemcpyHostToDevice), "copy del");

    strata::primo::fused_add_rmsnorm(d_res, d_del, d_w, d_out, n_embd, n_rows, eps, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync rmsnorm");

    std::vector<float> got_res(h_res.size()), got_out(h_res.size());
    ck_cuda(cudaMemcpy(got_res.data(), d_res, got_res.size() * sizeof(float), cudaMemcpyDeviceToHost), "read res");
    ck_cuda(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "read out");

    double err_res = 0.0, err_out = 0.0;
    for (size_t i = 0; i < ref_res.size(); ++i) {
        err_res = std::max(err_res, std::fabs((double) got_res[i] - ref_res[i]));
        err_out = std::max(err_out, std::fabs((double) got_out[i] - ref_out[i]));
    }
    char label[128];
    std::snprintf(label, sizeof(label), "fused_add_rmsnorm(embd=%d rows=%d w=%d) res=%.2e out=%.2e",
                  n_embd, n_rows, with_weight ? 1 : 0, err_res, err_out);
    check(err_res < 1e-6 && err_out < 1e-5, label);

    cudaFree(d_res);
    cudaFree(d_del);
    cudaFree(d_out);
    if (d_w) cudaFree(d_w);
}

void test_bf16_vec(size_t n) {
    std::mt19937 rng(99 + (unsigned) n);
    std::uniform_int_distribution<uint32_t> dist(0, 65535);
    std::vector<uint16_t> h_src(n);
    std::vector<float> ref(n);
    for (size_t i = 0; i < n; ++i) {
        uint16_t b = (uint16_t) dist(rng);
        // Avoid NaN payloads so bitwise compare is meaningful across bit patterns
        if ((b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0) b &= 0xFF80u;
        h_src[i] = b;
        uint32_t u = (uint32_t) b << 16;
        std::memcpy(&ref[i], &u, sizeof(float));
    }
    uint16_t* d_src = nullptr;
    float* d_dst = nullptr;
    ck_cuda(cudaMalloc(&d_src, std::max<size_t>(n, 1) * sizeof(uint16_t)), "malloc bf16 src");
    ck_cuda(cudaMalloc(&d_dst, std::max<size_t>(n, 1) * sizeof(float)), "malloc bf16 dst");
    if (n > 0) ck_cuda(cudaMemcpy(d_src, h_src.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy bf16");
    strata::primo::bf16_to_f32_vec(d_src, d_dst, n, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync bf16");
    std::vector<float> got(n);
    if (n > 0) ck_cuda(cudaMemcpy(got.data(), d_dst, n * sizeof(float), cudaMemcpyDeviceToHost), "read bf16");
    const bool eq = n == 0 || std::memcmp(got.data(), ref.data(), n * sizeof(float)) == 0;
    char label[96];
    std::snprintf(label, sizeof(label), "bf16_to_f32_vec(n=%zu) bitwise exact", n);
    check(eq, label);
    cudaFree(d_src);
    cudaFree(d_dst);
}

void test_add_vec(size_t n) {
    std::mt19937 rng(777 + (unsigned) n);
    std::uniform_real_distribution<float> u(-5.f, 5.f);
    std::vector<float> a(n), b(n), ref(n), got(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = u(rng);
        b[i] = u(rng);
        ref[i] = a[i] + b[i];
    }
    float *da = nullptr, *db = nullptr;
    ck_cuda(cudaMalloc(&da, std::max<size_t>(n, 1) * sizeof(float)), "malloc a");
    ck_cuda(cudaMalloc(&db, std::max<size_t>(n, 1) * sizeof(float)), "malloc b");
    if (n > 0) {
        ck_cuda(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy a");
        ck_cuda(cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice), "copy b");
    }
    strata::primo::add_vec_f32(da, db, n, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync add");
    if (n > 0) ck_cuda(cudaMemcpy(got.data(), da, n * sizeof(float), cudaMemcpyDeviceToHost), "read a");
    const bool eq = n == 0 || std::memcmp(got.data(), ref.data(), n * sizeof(float)) == 0;
    char label[96];
    std::snprintf(label, sizeof(label), "add_vec_f32(n=%zu) bitwise exact", n);
    check(eq, label);
    cudaFree(da);
    cudaFree(db);
}

void test_qsa_kv_append_f16(int64_t pos0, int n_tok, int kv_heads, int head_dim, int page_size) {
    std::mt19937 rng(4242 + (unsigned) pos0 + (unsigned) n_tok * 13);
    std::uniform_real_distribution<float> u(-16.f, 16.f);

    const int64_t n_pages = (pos0 + n_tok + page_size - 1) / page_size + 2;
    std::vector<int32_t> pt((size_t) n_pages);
    for (int64_t i = 0; i < n_pages; ++i) pt[(size_t) i] = (int32_t) (n_pages - 1 - i);  // non-identity permutation

    const size_t pool_elems = (size_t) n_pages * (size_t) kv_heads * (size_t) page_size * (size_t) head_dim;
    std::vector<uint16_t> ref_k(pool_elems, 0xBEEFu), ref_v(pool_elems, 0xCAFEu);
    const size_t in_elems = (size_t) n_tok * (size_t) kv_heads * (size_t) head_dim;
    std::vector<float> hk(in_elems), hv(in_elems);
    for (size_t i = 0; i < in_elems; ++i) {
        hk[i] = u(rng);
        hv[i] = u(rng);
    }
    // Include edge values (0, -0, subnormal, inf) in row 0 when available
    if (in_elems >= 4) {
        hk[0] = 0.0f;
        hk[1] = -0.0f;
        hk[2] = 65504.0f;
        hk[3] = 1e-7f;
        hv[0] = -65504.0f;
        hv[1] = 1.5f;
        hv[2] = -3.25f;
        hv[3] = 1e-5f;
    }

    for (int t = 0; t < n_tok; ++t) {
        const int64_t p = pos0 + t;
        const int64_t pg = pt[(size_t) (p / page_size)];
        const int64_t sl = p % page_size;
        for (int h = 0; h < kv_heads; ++h) {
            const size_t dst_base = (((size_t) pg * (size_t) kv_heads + (size_t) h) * (size_t) page_size + (size_t) sl) *
                                    (size_t) head_dim;
            const size_t src_base = ((size_t) t * (size_t) kv_heads + (size_t) h) * (size_t) head_dim;
            for (int d = 0; d < head_dim; ++d) {
                ref_k[dst_base + (size_t) d] = strata::kernels::f16_from_f32(hk[src_base + (size_t) d]);
                ref_v[dst_base + (size_t) d] = strata::kernels::f16_from_f32(hv[src_base + (size_t) d]);
            }
        }
    }

    uint16_t *dk_pool = nullptr, *dv_pool = nullptr;
    int32_t* d_pt = nullptr;
    float *dk = nullptr, *dv = nullptr;
    ck_cuda(cudaMalloc(&dk_pool, pool_elems * sizeof(uint16_t)), "malloc k_pool");
    ck_cuda(cudaMalloc(&dv_pool, pool_elems * sizeof(uint16_t)), "malloc v_pool");
    ck_cuda(cudaMalloc(&d_pt, pt.size() * sizeof(int32_t)), "malloc pt");
    ck_cuda(cudaMalloc(&dk, std::max<size_t>(in_elems, 1) * sizeof(float)), "malloc kcur");
    ck_cuda(cudaMalloc(&dv, std::max<size_t>(in_elems, 1) * sizeof(float)), "malloc vcur");

    std::vector<uint16_t> init_k(pool_elems, 0xBEEFu), init_v(pool_elems, 0xCAFEu);
    ck_cuda(cudaMemcpy(dk_pool, init_k.data(), pool_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "init k_pool");
    ck_cuda(cudaMemcpy(dv_pool, init_v.data(), pool_elems * sizeof(uint16_t), cudaMemcpyHostToDevice), "init v_pool");
    ck_cuda(cudaMemcpy(d_pt, pt.data(), pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "copy pt");
    if (in_elems > 0) {
        ck_cuda(cudaMemcpy(dk, hk.data(), in_elems * sizeof(float), cudaMemcpyHostToDevice), "copy kcur");
        ck_cuda(cudaMemcpy(dv, hv.data(), in_elems * sizeof(float), cudaMemcpyHostToDevice), "copy vcur");
    }

    strata::primo::qsa_kv_append_f16_batch(dk_pool, dv_pool, d_pt, pos0, n_tok, dk, dv,
                                           kv_heads, head_dim, page_size, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync kv append");

    std::vector<uint16_t> got_k(pool_elems), got_v(pool_elems);
    ck_cuda(cudaMemcpy(got_k.data(), dk_pool, pool_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read k_pool");
    ck_cuda(cudaMemcpy(got_v.data(), dv_pool, pool_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read v_pool");

    const bool eq_k = std::memcmp(got_k.data(), ref_k.data(), pool_elems * sizeof(uint16_t)) == 0;
    const bool eq_v = std::memcmp(got_v.data(), ref_v.data(), pool_elems * sizeof(uint16_t)) == 0;
    char label[128];
    std::snprintf(label, sizeof(label), "qsa_kv_append_f16_batch(pos0=%lld n=%d kv=%d hd=%d) bitwise exact",
                  (long long) pos0, n_tok, kv_heads, head_dim);
    check(eq_k && eq_v, label);

    cudaFree(dk_pool);
    cudaFree(dv_pool);
    cudaFree(d_pt);
    cudaFree(dk);
    cudaFree(dv);
}

void test_mtp_pack_eh(int n_embd, int hc, int n_tok) {
    std::mt19937 rng(707 + n_embd + n_tok * 17);
    std::uniform_real_distribution<float> u(-4.f, 4.f);
    std::vector<float> en((size_t) n_tok * n_embd), hn((size_t) n_tok * hc * n_embd);
    for (float& v : en) v = u(rng);
    for (float& v : hn) v = u(rng);
    std::vector<float> ref((size_t) n_tok * hc * 2 * n_embd);
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < hc; ++c) {
            const size_t row = (size_t) (t * hc + c);
            std::memcpy(ref.data() + row * 2 * n_embd, en.data() + (size_t) t * n_embd, (size_t) n_embd * sizeof(float));
            std::memcpy(ref.data() + row * 2 * n_embd + n_embd, hn.data() + row * n_embd, (size_t) n_embd * sizeof(float));
        }
    }
    float *d_en = nullptr, *d_hn = nullptr, *d_out = nullptr;
    ck_cuda(cudaMalloc(&d_en, en.size() * sizeof(float)), "malloc en");
    ck_cuda(cudaMalloc(&d_hn, hn.size() * sizeof(float)), "malloc hn");
    ck_cuda(cudaMalloc(&d_out, ref.size() * sizeof(float)), "malloc out");
    ck_cuda(cudaMemcpy(d_en, en.data(), en.size() * sizeof(float), cudaMemcpyHostToDevice), "copy en");
    ck_cuda(cudaMemcpy(d_hn, hn.data(), hn.size() * sizeof(float), cudaMemcpyHostToDevice), "copy hn");
    strata::primo::mtp_pack_eh(d_en, d_hn, d_out, n_embd, hc, n_tok, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync pack_eh");
    std::vector<float> got(ref.size());
    ck_cuda(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "read out");
    const bool eq = std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0;
    char label[128];
    std::snprintf(label, sizeof(label), "mtp_pack_eh(embd=%d hc=%d tok=%d) bitwise exact", n_embd, hc, n_tok);
    check(eq, label);
    cudaFree(d_en);
    cudaFree(d_hn);
    cudaFree(d_out);
}

void test_dflash_store_and_mix(int n_embd, int n_tok, int64_t pos0) {
    std::mt19937 rng(808 + n_embd + n_tok);
    std::uniform_real_distribution<float> u(-3.f, 3.f);
    const int stride = n_embd * 6;
    const size_t cap_rows = (size_t) (pos0 + n_tok + 2);
    uint16_t* d_h4 = nullptr;
    float *d_src = nullptr, *d_w4 = nullptr, *d_out = nullptr;
    ck_cuda(cudaMalloc(&d_h4, cap_rows * 4 * (size_t) n_embd * sizeof(uint16_t)), "malloc h4");
    ck_cuda(cudaMemset(d_h4, 0, cap_rows * 4 * (size_t) n_embd * sizeof(uint16_t)), "zero h4");
    ck_cuda(cudaMalloc(&d_src, (size_t) n_tok * (size_t) stride * sizeof(float)), "malloc src");
    ck_cuda(cudaMalloc(&d_w4, 4 * sizeof(float)), "malloc w4");
    ck_cuda(cudaMalloc(&d_out, (size_t) n_tok * (size_t) n_embd * sizeof(float)), "malloc out");

    std::vector<std::vector<float>> slots(4, std::vector<float>((size_t) n_tok * (size_t) stride, 0.f));
    for (int s = 0; s < 4; ++s) {
        for (float& v : slots[(size_t) s]) v = u(rng);
        ck_cuda(cudaMemcpy(d_src, slots[(size_t) s].data(), slots[(size_t) s].size() * sizeof(float), cudaMemcpyHostToDevice), "copy src");
        strata::primo::dflash_store_h4_f16(d_src, stride, d_h4, pos0, s, n_embd, n_tok, nullptr);
    }
    const float w4[4] = {0.1f, 0.25f, 0.35f, 0.30f};
    ck_cuda(cudaMemcpy(d_w4, w4, sizeof(w4), cudaMemcpyHostToDevice), "copy w4");
    strata::primo::dflash_mix_ctx_f16(d_h4 + (size_t) pos0 * 4 * (size_t) n_embd, d_w4, d_out, n_embd, n_tok, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync dflash mix");

    std::vector<float> got((size_t) n_tok * (size_t) n_embd);
    ck_cuda(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "read mix");

    double max_err = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < n_embd; ++c) {
            double ref = 0.0;
            for (int s = 0; s < 4; ++s) {
                const uint16_t bits = strata::kernels::f16_from_f32(slots[(size_t) s][(size_t) t * stride + c]);
                ref += (double) w4[s] * (double) strata::kernels::f32_from_f16(bits);
            }
            max_err = std::max(max_err, std::fabs((double) got[(size_t) t * n_embd + c] - ref));
        }
    }
    char label[128];
    std::snprintf(label, sizeof(label), "dflash_store_h4_f16+mix(embd=%d tok=%d pos0=%lld) max_err=%.2e",
                  n_embd, n_tok, (long long) pos0, max_err);
    check(max_err < 1e-5, label);
    cudaFree(d_h4);
    cudaFree(d_src);
    cudaFree(d_w4);
    cudaFree(d_out);
}

void test_dflash_attend(int64_t n_past, int n_block, int swa_window, int n_head, int n_kv, int head_dim) {
    std::mt19937 rng(909 + (unsigned) n_past + (unsigned) swa_window * 7);
    std::uniform_real_distribution<float> u(-1.5f, 1.5f);
    const float scale = 1.f / std::sqrt((float) head_dim);

    std::vector<float> hq((size_t) n_block * n_head * head_dim);
    std::vector<float> hk_self((size_t) n_block * n_kv * head_dim), hv_self((size_t) n_block * n_kv * head_dim);
    std::vector<uint16_t> hk_ctx((size_t) n_past * n_kv * head_dim), hv_ctx((size_t) n_past * n_kv * head_dim);
    for (float& v : hq) v = u(rng);
    for (float& v : hk_self) v = u(rng);
    for (float& v : hv_self) v = u(rng);
    for (size_t i = 0; i < hk_ctx.size(); ++i) {
        hk_ctx[i] = strata::kernels::f16_from_f32(u(rng));
        hv_ctx[i] = strata::kernels::f16_from_f32(u(rng));
    }

    // FP64 reference
    std::vector<double> ref(hq.size(), 0.0);
    const int group = n_head / n_kv;
    for (int b = 0; b < n_block; ++b) {
        const int64_t past_lo = (swa_window > 0 && n_past + b + 1 > (int64_t) swa_window)
                                    ? (n_past + b + 1 - (int64_t) swa_window)
                                    : 0;
        for (int h = 0; h < n_head; ++h) {
            const int hk = h / group;
            const float* qv = hq.data() + ((size_t) b * n_head + h) * head_dim;
            const int64_t n_keys = (n_past - past_lo) + n_block;
            std::vector<double> sc((size_t) n_keys);
            double mx = -1e300;
            for (int64_t p = past_lo; p < n_past; ++p) {
                double d = 0.0;
                const uint16_t* kv = hk_ctx.data() + ((size_t) p * n_kv + hk) * head_dim;
                for (int i = 0; i < head_dim; ++i) d += (double) qv[i] * (double) strata::kernels::f32_from_f16(kv[i]);
                sc[(size_t) (p - past_lo)] = d * scale;
                mx = std::max(mx, sc[(size_t) (p - past_lo)]);
            }
            for (int j = 0; j < n_block; ++j) {
                double d = 0.0;
                const float* kv = hk_self.data() + ((size_t) j * n_kv + hk) * head_dim;
                for (int i = 0; i < head_dim; ++i) d += (double) qv[i] * (double) kv[i];
                const size_t idx = (size_t) (n_past - past_lo + j);
                sc[idx] = d * scale;
                mx = std::max(mx, sc[idx]);
            }
            double z = 0.0;
            for (double& s : sc) { s = std::exp(s - mx); z += s; }
            double* o = ref.data() + ((size_t) b * n_head + h) * head_dim;
            for (int64_t p = past_lo; p < n_past; ++p) {
                const double w = sc[(size_t) (p - past_lo)] / z;
                const uint16_t* vv = hv_ctx.data() + ((size_t) p * n_kv + hk) * head_dim;
                for (int i = 0; i < head_dim; ++i) o[i] += w * (double) strata::kernels::f32_from_f16(vv[i]);
            }
            for (int j = 0; j < n_block; ++j) {
                const double w = sc[(size_t) (n_past - past_lo + j)] / z;
                const float* vv = hv_self.data() + ((size_t) j * n_kv + hk) * head_dim;
                for (int i = 0; i < head_dim; ++i) o[i] += w * (double) vv[i];
            }
        }
    }

    float *dq = nullptr, *dks = nullptr, *dvs = nullptr, *dout = nullptr;
    uint16_t *dkc = nullptr, *dvc = nullptr;
    ck_cuda(cudaMalloc(&dq, hq.size() * sizeof(float)), "malloc q");
    ck_cuda(cudaMalloc(&dks, hk_self.size() * sizeof(float)), "malloc ks");
    ck_cuda(cudaMalloc(&dvs, hv_self.size() * sizeof(float)), "malloc vs");
    ck_cuda(cudaMalloc(&dout, hq.size() * sizeof(float)), "malloc out");
    ck_cuda(cudaMalloc(&dkc, std::max<size_t>(hk_ctx.size(), 1) * sizeof(uint16_t)), "malloc kc");
    ck_cuda(cudaMalloc(&dvc, std::max<size_t>(hv_ctx.size(), 1) * sizeof(uint16_t)), "malloc vc");
    ck_cuda(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice), "copy q");
    ck_cuda(cudaMemcpy(dks, hk_self.data(), hk_self.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ks");
    ck_cuda(cudaMemcpy(dvs, hv_self.data(), hv_self.size() * sizeof(float), cudaMemcpyHostToDevice), "copy vs");
    if (!hk_ctx.empty()) {
        ck_cuda(cudaMemcpy(dkc, hk_ctx.data(), hk_ctx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy kc");
        ck_cuda(cudaMemcpy(dvc, hv_ctx.data(), hv_ctx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy vc");
    }

    strata::primo::dflash_attend(dq, dkc, dvc, dks, dvs, dout, n_past, n_block, swa_window,
                                 n_head, n_kv, head_dim, scale, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync dflash_attend");

    std::vector<float> got(hq.size());
    ck_cuda(cudaMemcpy(got.data(), dout, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "read attend");
    double max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs((double) got[i] - ref[i]));
    char label[128];
    std::snprintf(label, sizeof(label), "dflash_attend(past=%lld blk=%d swa=%d H=%d KV=%d D=%d) max_err=%.2e",
                  (long long) n_past, n_block, swa_window, n_head, n_kv, head_dim, max_err);
    check(max_err < 1e-5, label);
    cudaFree(dq); cudaFree(dks); cudaFree(dvs); cudaFree(dout); cudaFree(dkc); cudaFree(dvc);
}

void test_dspark_rnn_and_pack(int rank, int n_embd, int n_vocab) {
    std::mt19937 rng(1010 + rank + n_embd);
    std::uniform_real_distribution<float> u(-2.f, 2.f);
    std::uniform_int_distribution<uint32_t> ub(0, 65535);

    std::vector<float> st((size_t) rank), h_out((size_t) n_embd), mctx((size_t) n_embd);
    for (float& v : st) v = u(rng);
    for (float& v : h_out) v = u(rng);
    for (float& v : mctx) v = u(rng);
    const int n_tok_rows = 16, prev_tok = 9;
    std::vector<uint16_t> w1((size_t) n_tok_rows * rank);
    for (uint16_t& b : w1) {
        b = (uint16_t) ub(rng);
        if ((b & 0x7F80u) == 0x7F80u) b &= 0x7F00u;
    }

    float *d_st = nullptr, *d_ho = nullptr, *d_mc = nullptr, *d_z = nullptr;
    uint16_t* d_w1 = nullptr;
    const size_t z_len = (size_t) (2 * rank + 2 * n_embd);
    ck_cuda(cudaMalloc(&d_st, st.size() * sizeof(float)), "malloc st");
    ck_cuda(cudaMalloc(&d_ho, h_out.size() * sizeof(float)), "malloc ho");
    ck_cuda(cudaMalloc(&d_mc, mctx.size() * sizeof(float)), "malloc mc");
    ck_cuda(cudaMalloc(&d_w1, w1.size() * sizeof(uint16_t)), "malloc w1");
    ck_cuda(cudaMalloc(&d_z, z_len * sizeof(float)), "malloc z");
    ck_cuda(cudaMemcpy(d_st, st.data(), st.size() * sizeof(float), cudaMemcpyHostToDevice), "copy st");
    ck_cuda(cudaMemcpy(d_ho, h_out.data(), h_out.size() * sizeof(float), cudaMemcpyHostToDevice), "copy ho");
    ck_cuda(cudaMemcpy(d_mc, mctx.data(), mctx.size() * sizeof(float), cudaMemcpyHostToDevice), "copy mc");
    ck_cuda(cudaMemcpy(d_w1, w1.data(), w1.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy w1");

    std::vector<float> emb((size_t) rank);
    for (int i = 0; i < rank; ++i) {
        uint32_t bits = (uint32_t) w1[(size_t) prev_tok * rank + i] << 16;
        std::memcpy(&emb[(size_t) i], &bits, sizeof(float));
    }
    for (int mode = 0; mode < 3; ++mode) {
        strata::primo::dspark_pack_z(d_st, d_w1, prev_tok, d_ho, d_mc, d_z, rank, n_embd, mode, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync pack_z");
        std::vector<float> got(z_len), ref(z_len);
        ck_cuda(cudaMemcpy(got.data(), d_z, z_len * sizeof(float), cudaMemcpyDeviceToHost), "read z");
        auto put = [&](size_t off, const std::vector<float>& src) {
            std::memcpy(ref.data() + off, src.data(), src.size() * sizeof(float));
        };
        if (mode == 0) { put(0, st); put(rank, emb); put(2 * rank, h_out); put(2 * rank + n_embd, mctx); }
        else if (mode == 1) { put(0, st); put(rank, emb); put(2 * rank, mctx); put(2 * rank + n_embd, h_out); }
        else { put(0, emb); put(rank, st); put(2 * rank, h_out); put(2 * rank + n_embd, mctx); }
        char label[96];
        std::snprintf(label, sizeof(label), "dspark_pack_z(mode=%d) bitwise exact", mode);
        check(std::memcmp(got.data(), ref.data(), z_len * sizeof(float)) == 0, label);
    }

    // RNN step + bias add
    std::vector<float> proj((size_t) 3 * rank), bias((size_t) 3 * rank);
    for (float& v : proj) v = u(rng);
    for (float& v : bias) v = u(rng);
    float *d_proj = nullptr, *d_bias = nullptr, *d_ov = nullptr;
    ck_cuda(cudaMalloc(&d_proj, proj.size() * sizeof(float)), "malloc proj");
    ck_cuda(cudaMalloc(&d_bias, bias.size() * sizeof(float)), "malloc bias");
    ck_cuda(cudaMalloc(&d_ov, (size_t) rank * sizeof(float)), "malloc ov");
    ck_cuda(cudaMemcpy(d_proj, proj.data(), proj.size() * sizeof(float), cudaMemcpyHostToDevice), "copy proj");
    ck_cuda(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice), "copy bias");
    strata::primo::dspark_rnn_step(d_st, d_proj, d_bias, d_ov, rank, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync rnn_step");
    std::vector<float> got_st((size_t) rank), got_ov((size_t) rank);
    ck_cuda(cudaMemcpy(got_st.data(), d_st, (size_t) rank * sizeof(float), cudaMemcpyDeviceToHost), "read st");
    ck_cuda(cudaMemcpy(got_ov.data(), d_ov, (size_t) rank * sizeof(float), cudaMemcpyDeviceToHost), "read ov");
    double err_st = 0.0, err_ov = 0.0;
    for (int i = 0; i < rank; ++i) {
        const double g = 1.0 / (1.0 + std::exp(-((double) proj[i] + bias[i])));
        const double c = std::tanh((double) proj[rank + i] + bias[rank + i]);
        const double r_st = g * st[i] + (1.0 - g) * c;
        const double r_ov = std::tanh((double) proj[2 * rank + i] + bias[2 * rank + i]);
        err_st = std::max(err_st, std::fabs((double) got_st[i] - r_st));
        err_ov = std::max(err_ov, std::fabs((double) got_ov[i] - r_ov));
    }
    char label[128];
    std::snprintf(label, sizeof(label), "dspark_rnn_step(rank=%d) err_st=%.2e err_ov=%.2e", rank, err_st, err_ov);
    check(err_st < 1e-6 && err_ov < 1e-6, label);

    std::vector<float> lg((size_t) n_vocab), del((size_t) n_vocab), b2((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) { lg[i] = u(rng); del[i] = u(rng); b2[i] = u(rng); }
    float *d_lg = nullptr, *d_del = nullptr, *d_b2 = nullptr;
    ck_cuda(cudaMalloc(&d_lg, lg.size() * sizeof(float)), "malloc lg");
    ck_cuda(cudaMalloc(&d_del, del.size() * sizeof(float)), "malloc del");
    ck_cuda(cudaMalloc(&d_b2, b2.size() * sizeof(float)), "malloc b2");
    ck_cuda(cudaMemcpy(d_lg, lg.data(), lg.size() * sizeof(float), cudaMemcpyHostToDevice), "copy lg");
    ck_cuda(cudaMemcpy(d_del, del.data(), del.size() * sizeof(float), cudaMemcpyHostToDevice), "copy del");
    ck_cuda(cudaMemcpy(d_b2, b2.data(), b2.size() * sizeof(float), cudaMemcpyHostToDevice), "copy b2");
    strata::primo::dspark_add_bias_vec(d_lg, d_del, d_b2, n_vocab, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync bias_vec");
    std::vector<float> got_lg((size_t) n_vocab);
    ck_cuda(cudaMemcpy(got_lg.data(), d_lg, lg.size() * sizeof(float), cudaMemcpyDeviceToHost), "read lg");
    double err_lg = 0.0;
    for (int i = 0; i < n_vocab; ++i) err_lg = std::max(err_lg, std::fabs((double) got_lg[i] - ((double) lg[i] + del[i] + b2[i])));
    std::snprintf(label, sizeof(label), "dspark_add_bias_vec(n=%d) max_err=%.2e", n_vocab, err_lg);
    check(err_lg < 1e-6, label);

    cudaFree(d_st); cudaFree(d_ho); cudaFree(d_mc); cudaFree(d_w1); cudaFree(d_z);
    cudaFree(d_proj); cudaFree(d_bias); cudaFree(d_ov);
    cudaFree(d_lg); cudaFree(d_del); cudaFree(d_b2);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("primo_kernels_test: no GPU available, skipping\n");
        return 77;
    }

    test_moe_round_accum(2048, 32, 8, 3);
    test_moe_round_accum(2304, 16, 8, 4);
    test_moe_round_accum(2560, 24, 10, 5);
    test_moe_round_accum(257, 12, 8, 3);

    test_fused_add_rmsnorm(2048, 16, true);
    test_fused_add_rmsnorm(2304, 8, false);
    test_fused_add_rmsnorm(257, 7, true);

    for (size_t n : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(15), size_t(4099), size_t(65536)}) {
        test_bf16_vec(n);
    }
    for (size_t n : {size_t(0), size_t(3), size_t(4), size_t(1027), size_t(32768)}) {
        test_add_vec(n);
    }

    test_qsa_kv_append_f16(0, 1, 2, 256, 4);
    test_qsa_kv_append_f16(3, 15, 2, 256, 4);
    test_qsa_kv_append_f16(2047, 257, 2, 256, 4);

    test_mtp_pack_eh(2560, 4, 1);
    test_mtp_pack_eh(2560, 4, 7);
    test_mtp_pack_eh(257, 4, 3);

    test_dflash_store_and_mix(2304, 16, 5);
    test_dflash_attend(64, 8, 0, 24, 8, 128);
    test_dflash_attend(1200, 8, 1025, 24, 8, 128);
    test_dflash_attend(1, 4, 1025, 24, 8, 128);
    test_dspark_rnn_and_pack(256, 2304, 200058);

    std::printf("primo_kernels_test: %d/%d checks passed\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
