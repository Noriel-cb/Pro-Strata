// src/poly/kv_q4_test.cpp - strata-poly's 4-bit attention cache (--kv q4_0, and the values of --kv k8v4) against
// host references and against strata's own q4_0 cache, on a card, without a model:
//   1. store_q4(): codes and scales against a host reference of strata's rule (d = the value of largest magnitude
//      / -8, of two of the same magnitude the larger; q = clamp(trunc(x / d + 8.5), 0, 15) with the product and the
//      8.5 one fused operation), with ties, a zero block and mixed magnitudes; and against strata's kv_append_q4()
//      on the same rows, block_q4_0's d and qs to the byte;
//   2. store_q4_at() with a ring: the rows land at (*at + r) % ring and equal store_q4()'s from the same position;
//   3. hadamard256(): against the transform in doubles, twice is the identity, and strata's fwht256_cuda() to the bit;
//   4. attend() over q4_0 keys and values, q8_0 keys over q4_0 values, and q8_0 over q8_0 (the control), Qwen3.6's
//      heads (256 values, 16 over 2) and a group of 3 (the other score kernel), against attention in doubles over
//      the values the codes hold; a token alone, beside others, and from a position on the card the same bits;
//   5. attend_batch() over the same caches against attend_batch() over fp16 caches of the same values (to the bit
//      where the workspace holds a whole block of keys, within 1e-4 where it splits one), and against attend();
//   6. the rotation as Qwen35 wires it (keys and values rotated before they are stored, the queries before
//      attend(), the result after) against attention in doubles over the values before any rounding: within the
//      4-bit rounding, and closer than the same cache without the rotation, on keys with a few large channels.
// usage: poly_kv_q4_test   (exit 0 prints "poly_kv_q4_test: PASS")
#include "strata/kernels/kv_q4.hpp"
#include "strata/poly/kernels.hpp"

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

using namespace strata::poly;

constexpr int kDim = 256;

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "poly_kv_q4_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void fail(const char* what) {
    std::printf("FAIL %s\n", what);
    ++g_fail;
}

template <typename T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { ck(cudaMalloc((void**) &p, (count ? count : 1) * sizeof(T)), "cudaMalloc"); }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { up(v); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& v) {
        ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    std::vector<T> down(size_t count = 0) const {
        std::vector<T> v(count ? count : n);
        ck(cudaMemcpy(v.data(), p, v.size() * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return v;
    }
};

uint16_t half_bits(float x) {
    const __half h = __float2half(x);
    uint16_t b;
    std::memcpy(&b, &h, sizeof b);
    return b;
}

float half_value(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, sizeof h);
    return __half2float(h);
}

// mt19937's raw output, so every standard library draws the same numbers
double uniform(std::mt19937& rng) { return (rng() + 0.5) / 4294967296.0; }
float normal(std::mt19937& rng) {
    const double u = uniform(rng), v = uniform(rng);
    return (float) (std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}
// over five orders of magnitude and either sign, so small and large values share a block
float mixed(std::mt19937& rng) {
    const float mag = (float) std::pow(10.0, -4.0 + 7.0 * uniform(rng));
    return uniform(rng) < 0.5 ? -mag : mag;
}

// ---- the host's q4_0 ----

// One 32-value block by strata's rule, the device's operations in the device's order.
void q4_block(const float* x, uint8_t* qs, uint16_t* d_bits) {
    float amax = std::fabs(x[0]), mval = x[0];
    for (int j = 1; j < 32; ++j) {
        const float a = std::fabs(x[j]), v = x[j];
        if (a > amax || (a == amax && v > mval)) {
            amax = a;
            mval = v;
        }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    *d_bits = half_bits(d);
    for (int j = 0; j < 16; ++j) {
        const int lo = (int) std::fma(x[j], id, 8.5f), hi = (int) std::fma(x[j + 16], id, 8.5f);
        qs[j] = (uint8_t) (std::clamp(lo, 0, 15) | (std::clamp(hi, 0, 15) << 4));
    }
}

// A q4_0 cache's value at index e (the fp16 cache's index), and a q8_0 cache's.
float q4_at(const std::vector<uint8_t>& nib, const std::vector<uint16_t>& sc, size_t e) {
    const unsigned b = nib[(e >> 5) * 16 + (e & 15)];
    return (float) ((int) ((e & 16) ? b >> 4 : b & 15) - 8) * half_value(sc[e / 32]);
}
float q8_at(const std::vector<int8_t>& codes, const std::vector<uint16_t>& sc, size_t e) {
    return (float) codes[e] * half_value(sc[e / 32]);
}

// ---- 1. store_q4 ----

void store_bytes(int rows, int n, std::mt19937& rng) {
    const int nb = n / 32;
    std::vector<float> x((size_t) rows * n);
    for (float& v : x) v = mixed(rng);
    // ties of magnitude in either order, a block of zeros, one of one value, and the largest at either end
    if (rows >= 1 && nb >= 6) {
        float* b0 = x.data();
        for (int j = 0; j < 32; ++j) b0[j] = 0.01f * (float) (j - 16);
        b0[3] = 2.5f, b0[17] = -2.5f;
        float* b1 = x.data() + 32;
        for (int j = 0; j < 32; ++j) b1[j] = 0.01f * (float) (j - 16);
        b1[3] = -2.5f, b1[17] = 2.5f;
        std::fill(x.begin() + 64, x.begin() + 96, 0.0f);
        std::fill(x.begin() + 96, x.begin() + 128, -0.75f);
        for (int j = 128; j < 192; ++j) x[j] = 0.01f * (float) (j % 32 - 16);
        x[128] = -40.f, x[191] = 40.f;
    }
    std::vector<uint8_t> want((size_t) rows * n / 2);
    std::vector<uint16_t> want_sc((size_t) rows * nb);
    for (size_t b = 0; b < want_sc.size(); ++b) q4_block(x.data() + b * 32, want.data() + b * 16, &want_sc[b]);

    Dev<float> dx(x);
    Dev<uint8_t> dcodes(want.size());
    Dev<uint16_t> dsc(want_sc.size());
    store_q4(dx.p, dcodes.p, dsc.p, n, 0, rows, nullptr);
    ck(cudaDeviceSynchronize(), "store_q4");
    const std::vector<uint8_t> got = dcodes.down();
    const std::vector<uint16_t> got_sc = dsc.down();
    size_t bad = 0, first = 0;
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i] != want[i] && !bad++) first = i;
    size_t bad_sc = 0;
    for (size_t i = 0; i < got_sc.size(); ++i) bad_sc += got_sc[i] != want_sc[i];
    // and what they decode to: within a step of the value (the top of the range clamps a step short)
    float worst = 0.f;
    for (size_t e = 0; e < x.size(); ++e) {
        const float d = std::fabs(half_value(got_sc[e / 32]));
        worst = std::max(worst, std::fabs(q4_at(got, got_sc, e) - x[e]) - (d * 1.002f + 1e-7f));
    }
    char what[160];
    std::snprintf(what, sizeof what, "store_q4 rows %d n %d: %zu code bytes and %zu scales off the host's%s", rows, n,
                  bad, bad_sc, worst > 0.f ? ", a value further than a step" : "");
    if (bad || bad_sc || worst > 0.f) {
        if (bad) std::printf("  first at byte %zu: host 0x%02x card 0x%02x\n", first, want[first], got[first]);
        fail(what);
    } else {
        std::printf("ok   %s\n", what);
    }
}

// strata's kv_append_q4() on the same rows (pages of one row, so its row t of head h is block row t * kv + h).
void store_vs_strata(std::mt19937& rng) {
    constexpr int kKv = 2, kRows = 37, n = kKv * kDim, nb = n / 32;
    std::vector<float> k((size_t) kRows * n), v(k.size());
    for (float& x : k) x = normal(rng);
    for (float& x : v) x = mixed(rng);
    strata::kernels::QsaShapes s;
    s.n_head = 16, s.n_head_kv = kKv, s.head_dim = kDim, s.page_size = 1;
    std::vector<int32_t> table(kRows);
    for (int i = 0; i < kRows; ++i) table[i] = i;
    Dev<float> dk(k), dv(v);
    Dev<int32_t> dtable(table);
    const size_t pool = (size_t) kRows * kKv * (kDim / 32) * sizeof(strata::kernels::block_q4_0);
    Dev<uint8_t> kpool(pool), vpool(pool);
    strata::kernels::kv_append_q4(kpool.p, vpool.p, dtable.p, 0, kRows, dk.p, dv.p, s, nullptr);
    Dev<uint8_t> kc((size_t) kRows * n / 2), vc(kc.n);
    Dev<uint16_t> ks((size_t) kRows * nb), vs(ks.n);
    store_q4(dk.p, kc.p, ks.p, n, 0, kRows, nullptr);
    store_q4(dv.p, vc.p, vs.p, n, 0, kRows, nullptr);
    ck(cudaDeviceSynchronize(), "kv_append_q4 / store_q4");
    int bad = 0;
    for (int side = 0; side < 2; ++side) {
        const std::vector<uint8_t> blocks = (side ? vpool : kpool).down();
        const std::vector<uint8_t> codes = (side ? vc : kc).down();
        const std::vector<uint16_t> sc = (side ? vs : ks).down();
        for (size_t b = 0; b < sc.size(); ++b) {   // block b of the cache: row b / nb, head (b % nb) / 8, block b % 8
            strata::kernels::block_q4_0 blk;
            std::memcpy(&blk, blocks.data() + b * sizeof blk, sizeof blk);
            bad += blk.d != sc[b] || std::memcmp(blk.qs, codes.data() + b * 16, 16) != 0;
        }
    }
    if (bad) {
        char what[120];
        std::snprintf(what, sizeof what, "store_q4 against strata's kv_append_q4: %d of %d blocks differ", bad,
                      2 * kRows * nb);
        fail(what);
    } else {
        std::printf("ok   store_q4 against strata's kv_append_q4: %d blocks, the same bytes\n", 2 * kRows * nb);
    }
}

// ---- 2. store_q4_at ----

void store_ring(std::mt19937& rng) {
    const int n = 512, nb = n / 32, rows = 3, ring = 5;
    const long long at = 4;   // rows 4, 0 and 1
    std::vector<float> x((size_t) rows * n);
    for (float& v : x) v = mixed(rng);
    Dev<float> dx(x);
    Dev<long long> dat(std::vector<long long>{at});
    Dev<uint8_t> rc((size_t) ring * n / 2), pc((size_t) (at + rows) * n / 2);
    Dev<uint16_t> rs((size_t) ring * nb), ps((size_t) (at + rows) * nb);
    store_q4_at(dx.p, rc.p, rs.p, n, dat.p, rows, ring, nullptr);
    store_q4(dx.p, pc.p, ps.p, n, at, rows, nullptr);
    ck(cudaDeviceSynchronize(), "store_q4_at");
    const auto rcv = rc.down(), pcv = pc.down();
    const auto rsv = rs.down(), psv = ps.down();
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        const size_t rr = (size_t) ((at + r) % ring), pr = (size_t) (at + r);
        bad += std::memcmp(rcv.data() + rr * n / 2, pcv.data() + pr * n / 2, n / 2) != 0;
        bad += std::memcmp(rsv.data() + rr * nb, psv.data() + pr * nb, nb * sizeof(uint16_t)) != 0;
    }
    if (bad) fail("store_q4_at with a ring: a row differs from store_q4's");
    else std::printf("ok   store_q4_at with a ring: rows 4, 0, 1 as store_q4 writes them from 4\n");
}

// ---- 3. hadamard256 ----

void rotation(std::mt19937& rng) {
    constexpr int kRows = 64;
    std::vector<float> x((size_t) kRows * kDim);
    for (float& v : x) v = normal(rng);
    for (int r = 0; r < kRows; ++r) x[(size_t) r * kDim + 7] *= 30.f;   // a large channel
    Dev<float> a(x), b(x.size()), c(x);
    hadamard256(a.p, kRows, nullptr);
    strata::kernels::fwht256_cuda(c.p, b.p, kRows, nullptr);
    ck(cudaDeviceSynchronize(), "hadamard256");
    const std::vector<float> once = a.down(), theirs = b.down();
    hadamard256(a.p, kRows, nullptr);
    ck(cudaDeviceSynchronize(), "hadamard256 twice");
    const std::vector<float> twice = a.down();
    double most = 0, most_back = 0, big = 0;
    for (int r = 0; r < kRows; ++r)
        for (int i = 0; i < kDim; ++i) {
            double y = 0;
            for (int j = 0; j < kDim; ++j) {
                int odd = 0;   // the sign of H[i][j]: the parity of the bits i and j share
                for (unsigned b = (unsigned) (i & j); b; b &= b - 1) odd ^= 1;
                y += (odd ? -1.0 : 1.0) * x[(size_t) r * kDim + j];
            }
            y /= 16.0;
            const size_t e = (size_t) r * kDim + i;
            most = std::max(most, std::fabs(once[e] - y));
            most_back = std::max(most_back, (double) std::fabs(twice[e] - x[e]));
            big = std::max(big, std::fabs(y));
        }
    const bool same = std::memcmp(once.data(), theirs.data(), once.size() * sizeof(float)) == 0;
    const bool ok = most <= 1e-5 * big && most_back <= 1e-5 * big && same;
    char what[200];
    std::snprintf(what, sizeof what,
                  "hadamard256: %.2e from the doubles, %.2e from the input after two (values up to %.1f), "
                  "strata's fwht256_cuda %s",
                  most, most_back, big, same ? "the same bits" : "DIFFERENT");
    if (ok) std::printf("ok   %s\n", what);
    else fail(what);
}

// ---- 4 and 5. attend() and attend_batch() over block caches ----

// A side of a cache: its codes on the card and the values they hold, for the doubles.
struct Side {
    bool q4 = false;
    std::vector<uint8_t> codes;   // q4_0's nibbles or q8_0's int8 codes, as bytes
    std::vector<uint16_t> sc;
    std::vector<float> val;       // the value at each index, as the card reads it
    Dev<uint8_t>* dc = nullptr;
    Dev<uint16_t>* ds = nullptr;
    Kvq8 kv() const { return Kvq8{(const int8_t*) dc->p, ds->p, q4}; }
    Side() = default;
    Side(const Side&) = delete;
    Side& operator=(const Side&) = delete;
    ~Side() {
        delete dc;
        delete ds;
    }
};

void make_side(Side& s, const std::vector<float>& x, int rows, int width, bool q4) {
    s.q4 = q4;
    Dev<float> dx(x);
    s.dc = new Dev<uint8_t>((size_t) rows * width / (q4 ? 2 : 1));
    s.ds = new Dev<uint16_t>((size_t) rows * width / 32);
    if (q4) store_q4(dx.p, s.dc->p, s.ds->p, width, 0, rows, nullptr);
    else store_q8(dx.p, (int8_t*) s.dc->p, s.ds->p, width, 0, rows, nullptr);
    ck(cudaDeviceSynchronize(), "store a side");
    s.codes = s.dc->down();
    s.sc = s.ds->down();
    s.val.resize(x.size());
    std::vector<int8_t> as8;
    if (!q4) as8.assign(s.codes.begin(), s.codes.end());
    for (size_t e = 0; e < x.size(); ++e) s.val[e] = q4 ? q4_at(s.codes, s.sc, e) : q8_at(as8, s.sc, e);
}

// Attention in doubles over K's and V's values for `rows` tokens from pos.
std::vector<double> exact(const std::vector<float>& q, const std::vector<float>& K, const std::vector<float>& V,
                          long long pos, int rows, int heads, int kv, float scale) {
    const int per = heads / kv, width = kv * kDim;
    std::vector<double> out((size_t) rows * heads * kDim, 0.0);
    for (int t = 0; t < rows; ++t)
        for (int h = 0; h < heads; ++h) {
            const int g = h / per;
            const float* qh = q.data() + ((size_t) t * heads + h) * kDim;
            const long long keys = pos + t + 1;
            std::vector<double> w(keys);
            double top = -1e300, z = 0;
            for (long long r = 0; r < keys; ++r) {
                const float* k = K.data() + (size_t) r * width + g * kDim;
                double s = 0;
                for (int i = 0; i < kDim; ++i) s += (double) qh[i] * k[i];
                top = std::max(top, w[r] = s * scale);
            }
            for (double& x : w) z += x = std::exp(x - top);
            double* o = out.data() + ((size_t) t * heads + h) * kDim;
            for (long long r = 0; r < keys; ++r) {
                const float* v = V.data() + (size_t) r * width + g * kDim;
                for (int i = 0; i < kDim; ++i) o[i] += w[r] * v[i];
            }
            for (int i = 0; i < kDim; ++i) o[i] /= z;
        }
    return out;
}

struct Shape {
    int heads, kv, rows;   // rows: the cache's
};

// attend() for `rows` tokens from pos, three ways, against the doubles: the call, each token alone, and from the
// position on the card
int check_attend(const Shape& sh, const Side& K, const Side& V, const std::vector<float>& q, const Dev<float>& dq,
                 Dev<float>& score, Dev<float>& out, Dev<long long>& at, long long pos, int rows, const char* name) {
    constexpr int kChunk = 8;
    const float scale = 1.f / 16.f;
    const size_t n = (size_t) rows * sh.heads * kDim, hq = (size_t) sh.heads * kDim;
    attend(dq.p, nullptr, nullptr, pos, rows, score.p, kChunk, out.p, kDim, sh.heads, sh.kv, scale, nullptr, 0, 0,
           false, nullptr, 0, 0, K.kv(), V.kv());
    const std::vector<float> call = out.down(n);
    std::vector<float> alone(n);
    for (int t = 0; t < rows; ++t) {
        attend(dq.p + t * hq, nullptr, nullptr, pos + t, 1, score.p, kChunk, out.p, kDim, sh.heads, sh.kv, scale,
               nullptr, 0, 0, false, nullptr, 0, 0, K.kv(), V.kv());
        ck(cudaMemcpy(alone.data() + t * hq, out.p, hq * sizeof(float), cudaMemcpyDeviceToHost), "alone");
    }
    ck(cudaMemcpy(at.p, &pos, sizeof pos, cudaMemcpyHostToDevice), "at");
    const int room = (int) std::min<long long>(pos + rows + 100, sh.rows);
    attend(dq.p, nullptr, nullptr, 0, rows, score.p, kChunk, out.p, kDim, sh.heads, sh.kv, scale, nullptr, 0, 0, false,
           at.p, room, 0, K.kv(), V.kv());
    const std::vector<float> card = out.down(n);
    ck(cudaDeviceSynchronize(), "attend");
    const std::vector<double> want = exact(q, K.val, V.val, pos, rows, sh.heads, sh.kv, scale);
    double most = 0, big = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(call[i] - want[i]);
        most = std::max(most, std::isnan(d) ? INFINITY : d);
        big = std::max(big, std::fabs(want[i]));
    }
    const bool same_alone = !std::memcmp(call.data(), alone.data(), n * sizeof(float));
    const bool same_card = !std::memcmp(call.data(), card.data(), n * sizeof(float));
    const bool ok = most <= 2e-5 * std::max(1.0, big) && same_alone && same_card;
    std::printf("%s attend %-9s %2d over %d, pos %5lld rows %d: %.2e from the doubles (results up to %.2f), alone %s, "
                "on the card %s\n",
                ok ? "ok  " : "FAIL", name, sh.heads, sh.kv, pos, rows, most, big, same_alone ? "same" : "DIFF",
                same_card ? "same" : "DIFF");
    if (!ok) ++g_fail;
    return ok ? 0 : 1;
}

// attend_batch() over the block caches against attend_batch() over fp16 caches of the same values, and against
// attend(); `work_rows` rows a workspace
void check_batch(void* blas, const Shape& sh, const Side& K, const Side& V, const Dev<uint16_t>& kh,
                 const Dev<uint16_t>& vh, const Dev<float>& dq, Dev<float>& score, size_t score_floats,
                 Dev<float>& work, Dev<uint16_t>& kv_work, Dev<float>& out, long long pos, int rows, int work_rows,
                 const char* name) {
    constexpr int kChunk = 8;
    const float scale = 1.f / 16.f;
    const int width = sh.kv * kDim;
    const size_t n = (size_t) rows * sh.heads * kDim, halves = (size_t) work_rows * width;
    attend_batch(blas, dq.p, kh.p, vh.p, pos, rows, score.p, score_floats, work.p, out.p, kDim, sh.heads, sh.kv, scale,
                 nullptr);
    const std::vector<float> f16 = out.down(n);
    attend_batch(blas, dq.p, nullptr, nullptr, pos, rows, score.p, score_floats, work.p, out.p, kDim, sh.heads, sh.kv,
                 scale, nullptr, 0, 0, false, K.kv(), V.kv(), kv_work.p, kv_work.p + halves, halves);
    const std::vector<float> blocks = out.down(n);
    std::vector<float> ref(n);
    for (int first = 0; first < rows; first += kChunk) {
        const int c = std::min(kChunk, rows - first);
        const size_t o = (size_t) first * sh.heads * kDim;
        attend(dq.p + o, nullptr, nullptr, pos + first, c, score.p, kChunk, out.p, kDim, sh.heads, sh.kv, scale,
               nullptr, 0, 0, false, nullptr, 0, 0, K.kv(), V.kv());
        ck(cudaMemcpy(ref.data() + o, out.p, (size_t) c * sh.heads * kDim * sizeof(float), cudaMemcpyDeviceToHost),
           "attend");
    }
    ck(cudaDeviceSynchronize(), "attend_batch");
    double most = 0, most_ref = 0, big = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(blocks[i] - f16[i]), r = std::fabs(blocks[i] - ref[i]);
        most = std::max(most, std::isnan(d) ? INFINITY : d);
        most_ref = std::max(most_ref, std::isnan(r) ? INFINITY : r);
        big = std::max(big, (double) std::fabs(ref[i]));
    }
    // the workspace holds a whole block of keys: the products read the same halves in the same blocks
    const bool whole = work_rows >= sh.rows;
    const bool same = !std::memcmp(blocks.data(), f16.data(), n * sizeof(float));
    const bool ok = (whole ? same : most <= 1e-4 * std::max(1.0, big)) && most_ref <= 4e-3 * std::max(1.0, big);
    char vs_f16[64];
    if (same) std::snprintf(vs_f16, sizeof vs_f16, "the fp16 cache's bits");
    else std::snprintf(vs_f16, sizeof vs_f16, "%.2e from the fp16 cache's", most);
    std::printf("%s batch  %-9s pos %5lld rows %4d, a workspace of %4d rows: %s, %.2e from attend() (results up to "
                "%.2f)\n",
                ok ? "ok  " : "FAIL", name, pos, rows, work_rows, vs_f16, most_ref, big);
    if (!ok) ++g_fail;
}

// The fp16 cache of a side's values, as the card's dequantization rounds them.
std::vector<uint16_t> halves_of(const Side& s) {
    std::vector<uint16_t> h(s.val.size());
    for (size_t i = 0; i < h.size(); ++i) h[i] = half_bits(s.val[i]);
    return h;
}

void attention(std::mt19937& rng) {
    const Shape qwen{16, 2, 2048}, three{6, 2, 2048};
    for (const Shape& sh : {qwen, three}) {
        const int width = sh.kv * kDim;
        std::vector<float> k((size_t) sh.rows * width), v(k.size());
        for (float& x : k) x = normal(rng);
        for (float& x : v) x = normal(rng);
        std::vector<float> q((size_t) 512 * sh.heads * kDim);
        for (float& x : q) x = 0.35f * normal(rng);
        Dev<float> dq(q), score((size_t) 8 * sh.heads * sh.rows), out(q.size());
        Dev<long long> at(1);
        Side K4, V4, K8, V8;
        make_side(K4, k, sh.rows, width, true);
        make_side(V4, v, sh.rows, width, true);
        make_side(K8, k, sh.rows, width, false);
        make_side(V8, v, sh.rows, width, false);
        struct Pair { const Side* k; const Side* v; const char* name; };
        const Pair pairs[] = {{&K4, &V4, "q4_0"}, {&K8, &V4, "k8v4"}, {&K8, &V8, "q8_0"}};
        for (const Pair& p : pairs)
            for (long long pos : {0LL, 5LL, 31LL, 32LL, 1000LL, 2040LL})
                for (int rows : {1, 2, 4, 8}) {
                    if (sh.heads != 16 && rows == 2) continue;
                    check_attend(sh, *p.k, *p.v, q, dq, score, out, at, pos, rows, p.name);
                }
        if (sh.heads != 16) continue;
        // a prompt batch
        void* blas = blas_create(nullptr);
        const size_t score_floats = size_t(4) << 20;
        Dev<float> bscore(score_floats), work((size_t) 512 * sh.heads * (kDim + kDim / 2 + 3) + 1);
        Dev<uint16_t> kv_work((size_t) 2 * sh.rows * width);
        for (const Pair& p : pairs) {
            if (p.v == &V8) continue;   // q8_0 has its own tests
            const Dev<uint16_t> kh(halves_of(*p.k)), vh(halves_of(*p.v));
            const struct { long long pos; int rows, work; } cases[] = {
                {0, 37, sh.rows}, {1000, 300, sh.rows}, {1536, 512, sh.rows}, {1000, 300, 100}, {1536, 512, 333}};
            for (const auto& c : cases)
                check_batch(blas, sh, *p.k, *p.v, kh, vh, dq, bscore, score_floats, work, kv_work, out, c.pos, c.rows,
                            c.work, p.name);
        }
        blas_destroy(blas);
    }
}

// ---- 6. the rotation as the engine wires it ----

void rotated_pipeline(std::mt19937& rng) {
    const int heads = 16, kv = 2, rows = 1024, width = kv * kDim, tokens = 4;
    const long long pos = rows - tokens;
    std::vector<float> k((size_t) rows * width), v(k.size());
    for (float& x : k) x = normal(rng);
    for (float& x : v) x = normal(rng);
    for (int r = 0; r < rows; ++r)   // keys with a few large channels, as real ones have
        for (int g = 0; g < kv; ++g)
            for (int c : {3, 77, 150, 201}) k[(size_t) r * width + g * kDim + c] *= 12.f;
    std::vector<float> q((size_t) tokens * heads * kDim);
    for (float& x : q) x = 0.25f * normal(rng);
    const float scale = 1.f / 16.f;
    const std::vector<double> want = exact(q, k, v, pos, tokens, heads, kv, scale);
    double norm = 0;
    for (double x : want) norm += x * x;
    norm = std::sqrt(norm / want.size());

    Dev<float> score((size_t) 8 * heads * rows), out(q.size());
    // rotated: keys, values and queries through hadamard256() before, the result after; or as they are
    auto run = [&](bool rot_k, bool rot_v, bool k_q4) {
        Dev<float> dk(k), dv(v), dq(q);
        if (rot_k) {
            hadamard256(dk.p, (int64_t) rows * kv, nullptr);
            hadamard256(dq.p, (int64_t) tokens * heads, nullptr);
        }
        if (rot_v) hadamard256(dv.p, (int64_t) rows * kv, nullptr);
        Dev<uint8_t> kc((size_t) rows * width / (k_q4 ? 2 : 1)), vc((size_t) rows * width / 2);
        Dev<uint16_t> ks((size_t) rows * width / 32), vs(ks.n);
        if (k_q4) store_q4(dk.p, kc.p, ks.p, width, 0, rows, nullptr);
        else store_q8(dk.p, (int8_t*) kc.p, ks.p, width, 0, rows, nullptr);
        store_q4(dv.p, vc.p, vs.p, width, 0, rows, nullptr);
        attend(dq.p, nullptr, nullptr, pos, tokens, score.p, 8, out.p, kDim, heads, kv, scale, nullptr, 0, 0, false,
               nullptr, 0, 0, Kvq8{(const int8_t*) kc.p, ks.p, k_q4}, Kvq8{(const int8_t*) vc.p, vs.p, true});
        if (rot_v) hadamard256(out.p, (int64_t) tokens * heads, nullptr);
        ck(cudaDeviceSynchronize(), "the rotated pipeline");
        const std::vector<float> got = out.down();
        double e = 0;
        for (size_t i = 0; i < got.size(); ++i) e += (got[i] - want[i]) * (got[i] - want[i]);
        return std::sqrt(e / got.size()) / norm;
    };
    const double rot = run(true, true, true), plain = run(false, false, true), k8v4 = run(false, true, false);
    // a query left unrotated against rotated keys scores the wrong thing: so far off it must fail
    const double wrong = [&] {
        Dev<float> dk(k), dv(v), dq(q);
        hadamard256(dk.p, (int64_t) rows * kv, nullptr);
        Dev<uint8_t> kc((size_t) rows * width / 2), vc(kc.n);
        Dev<uint16_t> ks((size_t) rows * width / 32), vs(ks.n);
        store_q4(dk.p, kc.p, ks.p, width, 0, rows, nullptr);
        store_q4(dv.p, vc.p, vs.p, width, 0, rows, nullptr);
        attend(dq.p, nullptr, nullptr, pos, tokens, score.p, 8, out.p, kDim, heads, kv, scale, nullptr, 0, 0, false,
               nullptr, 0, 0, Kvq8{(const int8_t*) kc.p, ks.p, true}, Kvq8{(const int8_t*) vc.p, vs.p, true});
        ck(cudaDeviceSynchronize(), "unrotated queries");
        const std::vector<float> got = out.down();
        double e = 0;
        for (size_t i = 0; i < got.size(); ++i) e += (got[i] - want[i]) * (got[i] - want[i]);
        return std::sqrt(e / got.size()) / norm;
    }();
    const bool ok = rot < 0.15 && k8v4 < 0.15 && rot < plain && wrong > 4 * rot;
    char what[220];
    std::snprintf(what, sizeof what,
                  "the rotation: RMS error of the results %.4f rotated (q4_0), %.4f unrotated, %.4f k8v4 (keys q8_0, "
                  "values rotated q4_0), %.4f with the queries left unrotated",
                  rot, plain, k8v4, wrong);
    if (ok) std::printf("ok   %s\n", what);
    else fail(what);
}

}  // namespace

int main() {
    ck(cudaSetDevice(0), "cudaSetDevice");
    std::mt19937 rng(0x5134u);
    for (int t = 0; t < 4; ++t)
        for (int rows : {1, 3, 7})
            for (int n : {256, 512}) store_bytes(rows, n, rng);
    store_vs_strata(rng);
    store_ring(rng);
    rotation(rng);
    attention(rng);
    rotated_pipeline(rng);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        return 1;
    }
    if (g_fail) {
        std::printf("poly_kv_q4_test: FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("poly_kv_q4_test: PASS\n");
    return 0;
}
