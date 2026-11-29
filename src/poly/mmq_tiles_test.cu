// src/poly/mmq_tiles_test.cu - the size-class launches of STRATA_POLY_STAGED_TILES (engine.cpp, moe_rows) give the same
// results as one launch: to the bit, except on a card whose MMQ uses stream-k (Mmq::split_exact()), where they are
// the same products added in another order and must agree within rounding.  llama.cpp's MMQ takes a launch's tile
// width from the largest expert in it, so the engine launches the experts of up to N rows apart from the larger
// ones, each class with bounds in which the other classes' experts have no rows, over rows laid out class after
// class.  That layout is built here the way the engine builds it, for row counts with many small experts, a few
// large, empty ones and equal ones.  Each type's products are also checked against the host: ggml's own
// dequantization of the matrices times the rows as MMQ's Q8_1 rounds them.
//
// usage: poly_mmq_tiles_test   (exit 0: every case agrees; 77: no card)
#include "mmq.hpp"

#include "ggml.h"   // ggml_get_type_traits: the host reference dequantizes with ggml's own code

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using strata::poly::Mmq;

namespace {

struct Quant { const char* name; int type; size_t block; };   // ggml_type, bytes of 256 values
// Q2_0 (PrismML): four blocks of 64 values in 256, 18 bytes each; NVFP4 (Inkling 2's experts): four blocks of 64,
// 36 bytes each (four UE4M3 scales, one a 16 values, then 32 bytes of E2M1 pairs)
constexpr Quant kQuants[] = {{"Q4_K", 12, 144}, {"Q5_K", 13, 176}, {"Q6_K", 14, 210}, {"Q2_0", 42, 72},
                             {"IQ1_S", 19, 50}, {"NVFP4", 40, 144}};
constexpr int kRows = 256, kCols = 512;   // a matrix of the shapes the experts have, 256 rows a multiple of 128

bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("%s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

// finite block scales: a half of 2^-3 where each type keeps its d (and dmin); Q2_0's d steps through 2^-4 to
// 1.75 * 2^-1 from block to block, so a product that took another block's scale would show
void fix_scales(const Quant& q, uint8_t* w, size_t bytes) {
    if (q.type == 42) {
        for (size_t b = 0; b < bytes / 18; ++b) { w[b * 18] = 0; w[b * 18 + 1] = (uint8_t) (0x2C + (b & 7)); }
        return;
    }
    // NVFP4: each 16 values' scale a different UE4M3 from 0x30 to 0x37 (2^-1 to 1.875 * 2^-1, which ggml halves),
    // so a product that took the neighbouring scale would show; never 0x7F, which ggml reads as zero
    if (q.type == 40) {
        for (size_t b = 0; b < bytes / 36; ++b)
            for (size_t s = 0; s < 4; ++s) w[b * 36 + s] = (uint8_t) (0x30 + ((b * 4 + s) & 7));
        return;
    }
    for (size_t b = 0; b < bytes / q.block; ++b) {
        uint8_t* p = &w[b * q.block];
        if (q.type == 14) { p[q.block - 2] = 0; p[q.block - 1] = 0x30; }
        else if (q.type == 19) { p[0] = 0; p[1] = 0x30; }
        else { p[0] = 0; p[1] = 0x30; p[2] = 0; p[3] = 0x30; }
    }
}

int tile_of(const std::vector<int>& t, int rows) {
    int k = 0;
    while (k < (int) t.size() && rows > t[(size_t) k]) ++k;
    return k;
}

// one case: the rows of each expert, the classes' limits; returns the number of rows that differ from one launch,
// to the bit where `exact`, else by more than 8 float epsilons of the case's largest value
int run_case(const Quant& q, const std::vector<int>& rows, const std::vector<int>& limits, bool exact,
             std::mt19937& rng) {
    const int n = (int) rows.size();
    const size_t per = (size_t) kRows * (kCols / 256) * q.block;
    std::vector<uint8_t> w(per * n + 4096, 0);   // zero bytes behind the matrices (kTail)
    for (size_t i = 0; i < per * n; ++i) w[i] = (uint8_t) rng();
    fix_scales(q, w.data(), per * n);
    const int total = std::accumulate(rows.begin(), rows.end(), 0);
    std::vector<float> x((size_t) total * kCols);
    for (auto& v : x) v = (float) ((rng() & 0xffff) / 32768.0 - 1.0);
    std::vector<int32_t> start(n + 1, 0);
    for (int e = 0; e < n; ++e) start[(size_t) e + 1] = start[(size_t) e] + rows[(size_t) e];

    // the reference: rows by expert, one launch
    std::vector<int32_t> iota(total), gather_ref(total);
    std::iota(iota.begin(), iota.end(), 0);
    std::iota(gather_ref.begin(), gather_ref.end(), 0);
    // the classes: rows class after class (an expert's rows in order), a bounds array for each class
    const int nclass = (int) limits.size() + 1;
    std::vector<int32_t> gather_cls, bounds((size_t) nclass * (n + 1)), most(nclass, 0);
    for (int k = 0, at = 0; k < nclass; ++k) {
        for (int e = 0; e < n; ++e) {
            bounds[(size_t) k * (n + 1) + e] = at;
            if (rows[(size_t) e] > 0 && tile_of(limits, rows[(size_t) e]) == k) {
                for (int r = 0; r < rows[(size_t) e]; ++r) gather_cls.push_back(start[(size_t) e] + r);
                at += rows[(size_t) e];
                most[(size_t) k] = std::max(most[(size_t) k], rows[(size_t) e]);
            }
        }
        bounds[(size_t) k * (n + 1) + n] = at;
    }
    std::vector<int32_t> ref_bounds(start.begin(), start.end());

    Mmq mmq;
    uint8_t* dw = (uint8_t*) upload(w);
    float* dx = upload(x);
    int32_t *d_iota = upload(iota), *d_gref = upload(gather_ref), *d_gcls = upload(gather_cls), *d_rb = upload(ref_bounds),
            *d_cb = upload(bounds);
    void* xq = nullptr;
    float *dref = nullptr, *dcls = nullptr;
    bool good = dw && dx && d_iota && d_gref && d_gcls && d_rb && d_cb;
    good = good && ok(cudaMalloc(&xq, Mmq::q8_bytes(total, kCols)), "xq") &&
           ok(cudaMalloc((void**) &dref, (size_t) total * kRows * 4), "ref") &&
           ok(cudaMalloc((void**) &dcls, (size_t) total * kRows * 4), "cls");
    int bad = -1;
    if (good) {
        cudaMemset(dref, 0, (size_t) total * kRows * 4);
        cudaMemset(dcls, 0, (size_t) total * kRows * 4);
        const int maxrows = *std::max_element(rows.begin(), rows.end());
        mmq.quantize(dx, d_gref, xq, q.type, kCols, kCols, total, nullptr);
        mmq.mul(dw, q.type, kRows, kCols, per, n, xq, d_rb, d_iota, total, maxrows, dref, kRows, nullptr);
        mmq.quantize(dx, d_gcls, xq, q.type, kCols, kCols, total, nullptr);
        for (int k = 0; k < nclass; ++k)
            if (most[(size_t) k] > 0)
                mmq.mul(dw, q.type, kRows, kCols, per, n, xq, d_cb + (size_t) k * (n + 1), d_iota, total, most[(size_t) k],
                        dcls, kRows, nullptr);
        if (ok(cudaDeviceSynchronize(), "run")) {
            std::vector<float> a((size_t) total * kRows), b((size_t) total * kRows);
            cudaMemcpy(a.data(), dref, a.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dcls, b.size() * 4, cudaMemcpyDeviceToHost);
            float big = 0;
            for (float v : a) big = std::max(big, std::fabs(v));
            const float tol = 8 * FLT_EPSILON * big;
            const auto near = [tol](float u, float v) { return std::fabs(u - v) <= tol; };
            bad = 0;   // row i of the class layout is row gather_cls[i] of the reference
            for (int i = 0; i < total; ++i) {
                const float* c = &b[(size_t) i * kRows];
                const float* r = &a[(size_t) gather_cls[(size_t) i] * kRows];
                if (exact ? std::memcmp(c, r, kRows * 4) != 0 : !std::equal(c, c + kRows, r, near)) ++bad;
            }
        }
    }
    for (void* p : {(void*) dw, (void*) dx, (void*) d_iota, (void*) d_gref, (void*) d_gcls, (void*) d_rb, (void*) d_cb, xq,
                    (void*) dref, (void*) dcls})
        if (p) cudaFree(p);
    return bad;
}

// The products of one launch against the host: each matrix dequantized by ggml's to_float, each row of x rounded as
// quantize_mmq_q8_1 rounds it (32 values a scale: amax / 127, roundf), the sums in double.  A row differs when any of
// its values is off by more than 4e-3 of the case's largest (the block sums some types keep in halves round at about
// 1e-3 of it).  Returns the rows that differ, or -1 where this build has no tile for the type.
int run_reference(const Quant& q, std::mt19937& rng) {
    if (!Mmq::fits(q.type, kRows, kCols)) {
        std::printf("FAIL %s: no MMQ tile for it in this build\n", q.name);
        return -1;
    }
    const std::vector<int> rows = {5, 0, 37, 1};   // an empty expert and a single row among them
    const int n = (int) rows.size(), total = std::accumulate(rows.begin(), rows.end(), 0);
    const size_t per = (size_t) kRows * (kCols / 256) * q.block, row_bytes = per / kRows;
    std::vector<uint8_t> w(per * n + 4096, 0);
    for (size_t i = 0; i < per * n; ++i) w[i] = (uint8_t) rng();
    fix_scales(q, w.data(), per * n);
    std::vector<float> x((size_t) total * kCols);
    for (auto& v : x) v = (float) ((rng() & 0xffff) / 32768.0 - 1.0);
    std::vector<int32_t> bounds(n + 1, 0), iota(total);
    for (int e = 0; e < n; ++e) bounds[(size_t) e + 1] = bounds[(size_t) e] + rows[(size_t) e];
    std::iota(iota.begin(), iota.end(), 0);

    // the host: x as MMQ rounds it, then each token's row times its expert's dequantized matrix
    std::vector<float> xr(x.size());
    for (size_t b = 0; b < x.size(); b += 32) {
        float amax = 0.f;
        for (size_t i = b; i < b + 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        for (size_t i = b; i < b + 32; ++i) xr[i] = amax == 0.f ? 0.f : std::round(x[i] * (127.f / amax)) * (amax / 127.f);
    }
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) q.type);
    std::vector<double> ref((size_t) total * kRows, 0.0);
    std::vector<float> wf((size_t) kRows * kCols);
    for (int e = 0; e < n; ++e) {
        for (int r = 0; r < kRows; ++r) tr->to_float(&w[(size_t) e * per + (size_t) r * row_bytes], &wf[(size_t) r * kCols], kCols);
        for (int t = bounds[(size_t) e]; t < bounds[(size_t) e + 1]; ++t)
            for (int r = 0; r < kRows; ++r) {
                double s = 0.0;
                for (int c = 0; c < kCols; ++c) s += (double) wf[(size_t) r * kCols + c] * xr[(size_t) t * kCols + c];
                if (q.type == 19) {
                    // IQ1_S keeps the exact unquantized 32-element sum in ds.y for its delta term (-1 +/- IQ1S_DELTA)
                    // rather than sum(xr); add the exact difference d1q * delta * (sum(x) - sum(xr)) per 32-value subblock.
                    const uint8_t* rowp = &w[(size_t) e * per + (size_t) r * row_bytes];
                    for (int kb = 0; kb < kCols / 256; ++kb) {
                        const uint8_t* bp = rowp + (size_t) kb * 50;
                        uint16_t dh = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
                        const double d = (double) ggml_fp16_to_fp32(dh);
                        for (int sb = 0; sb < 8; ++sb) {
                            const uint16_t qh = (uint16_t) bp[34 + 2 * sb] | ((uint16_t) bp[35 + 2 * sb] << 8);
                            const double d1q = d * (double) (2 * ((qh >> 12) & 7) + 1);
                            const double delta = (qh & 0x8000u) ? (-1.0 - 0.125) : (-1.0 + 0.125);
                            double sx = 0.0, sxr = 0.0;
                            for (int j = 0; j < 32; ++j) {
                                const size_t idx = (size_t) t * kCols + (size_t) kb * 256 + (size_t) sb * 32 + j;
                                sx += (double) x[idx];
                                sxr += (double) xr[idx];
                            }
                            s += d1q * delta * (sx - sxr);
                        }
                    }
                }
                ref[(size_t) t * kRows + r] = s;
            }
    }

    Mmq mmq;
    uint8_t* dw = (uint8_t*) upload(w);
    float* dx = upload(x);
    int32_t *d_iota = upload(iota), *d_b = upload(bounds);
    void* xq = nullptr;
    float* dout = nullptr;
    bool good = dw && dx && d_iota && d_b && ok(cudaMalloc(&xq, Mmq::q8_bytes(total, kCols)), "xq") &&
                ok(cudaMalloc((void**) &dout, (size_t) total * kRows * 4), "out");
    int bad = total;   // a launch that never ran differs everywhere
    if (good) {
        cudaMemset(dout, 0, (size_t) total * kRows * 4);
        mmq.quantize(dx, d_iota, xq, q.type, kCols, kCols, total, nullptr);
        mmq.mul(dw, q.type, kRows, kCols, per, n, xq, d_b, d_iota, total, *std::max_element(rows.begin(), rows.end()),
                dout, kRows, nullptr);
        if (ok(cudaDeviceSynchronize(), "run")) {
            std::vector<float> got((size_t) total * kRows);
            cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
            double big = 0.0, worst = 0.0;
            for (double v : ref) big = std::max(big, std::fabs(v));
            bad = 0;
            for (int t = 0; t < total; ++t) {
                bool row_bad = big == 0.0;   // a reference of zeros proves nothing
                for (int r = 0; r < kRows; ++r) {
                    const double d = std::fabs((double) got[(size_t) t * kRows + r] - ref[(size_t) t * kRows + r]);
                    worst = std::max(worst, d);
                    if (!(d <= 4e-3 * big)) row_bad = true;
                }
                bad += row_bad;
            }
            std::printf("%s against the host: %d tokens, largest gap %.2e of %.2f (%.1e of it)\n", q.name, total,
                        worst, big, big > 0.0 ? worst / big : 0.0);
        }
    }
    for (void* p : {(void*) dw, (void*) dx, (void*) d_iota, (void*) d_b, xq, (void*) dout})
        if (p) cudaFree(p);
    return bad;
}

// NVFP4 on Blackwell: Mmq::fits() leaves it out on purpose (its tiles take FP4 rows that mul() does not pass), so
// it is skipped there.  On every other card, a HIP one included, a type without a tile fails.
bool skipped_here(const Quant& q) {
#if defined(HIP_VERSION_MAJOR)
    (void) q;
    return false;
#else
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess) return false;
    return q.type == 40 && major == 12;
#endif
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no card: skipped\n");
        return 77;
    }
    std::mt19937 rng(7);
    struct Dist { const char* name; std::vector<int> rows; };
    std::vector<Dist> dists;
    {   // many small experts and a few large, as a prompt batch's staged experts are
        std::vector<int> r;
        for (int e = 0; e < 96; ++e) r.push_back(1 + (int) (rng() % 16) * (rng() % 4 == 0 ? 6 : 1));
        for (int e : {5, 40, 77}) r[(size_t) e] = 200 + (int) (rng() % 300);
        dists.push_back({"skewed", r});
    }
    {   // empty experts between the others, one with a single row
        std::vector<int> r(40, 0);
        for (int e = 0; e < 40; e += 3) r[(size_t) e] = 1 + (int) (rng() % 90);
        r[1] = 1;
        dists.push_back({"with empty", r});
    }
    dists.push_back({"all small", std::vector<int>(33, 7)});
    dists.push_back({"one class edge", std::vector<int>{8, 9, 16, 17, 32, 33, 64, 65, 8, 16, 32, 64}});
    const std::vector<std::vector<int>> limits = {{8, 16, 32}, {16}, {4, 8, 12, 16, 24, 32, 48}, {64}};
    int failures = 0, cases = 0;
    for (const Quant& q : kQuants) {
        if (skipped_here(q)) {
            std::printf("%s: skipped on Blackwell (no tile there by design)\n", q.name);
            continue;
        }
        const int against_host = run_reference(q, rng);
        ++cases;
        if (against_host != 0) {
            ++failures;
            if (against_host > 0) std::printf("FAIL %s against the host: %d rows differ\n", q.name, against_host);
            continue;   // no tile, or wrong products: the staged launches would say nothing more
        }
        const bool exact = Mmq::split_exact(q.type, kRows);
        if (!exact) std::printf("%s: this card's MMQ uses stream-k, compared within rounding\n", q.name);
        for (const Dist& d : dists)
            for (const auto& l : limits) {
                const int bad = run_case(q, d.rows, l, exact, rng);
                ++cases;
                if (bad != 0) {
                    ++failures;
                    std::printf("FAIL %s %s, %zu classes: %d rows differ%s\n", q.name, d.name, l.size() + 1, bad,
                                exact ? "" : " by more than rounding");
                }
            }
    }
    if (failures) {
        std::printf("FAIL: %d of %d cases\n", failures, cases);
        return 1;
    }
    std::printf("PASS cases=%d\n", cases);
    return 0;
}
