// tests/core/pack_test.cpp - strata-pack (include/strata/artifact/pack.hpp) on synthetic GGUFs: no model, no GPU.
//
// 1. The arithmetic, each against an independent formulation: SHA-256 against FIPS 180-4's vectors; the BF16
//    rounding against a nearest-of-two-neighbours search in double; the F16 rounding against a binary search over
//    every finite half, and every half back to itself.
// 2. convert(): each FORM path, its refusals, and what conversions.json records.
// 3. make_pack() on a 3-shard qwen4exp model in miniature with the real expert geometry (2560 x 640, two experts):
//    shard 1 metadata only, layer 1's down in shard 2 and its gate/up in shard 3 (native_experts.txt v4), Q8_0
//    projections that need --compat-bf16, a native PLE key, the PLE table that stays out.  The index rows are read
//    with the engine's own 19-field format (src/core/weights.cpp), the bytes in dense.bin checked, two runs compared
//    byte for byte.  Then the refusals: without --compat-bf16 (nothing written), shard 2 given as --gguf, another
//    architecture, an experts.bin in the way, a missing shard, a truncated shard.
// 4. With STRATA_PACK_TEST_LAYOUT (built beside the native expert kernels): native_experts.txt read back by the
//    engine's own expert_layout_load (src/kernels/cpu/expert_layout.cpp).
#include "gguf_fixture.hpp"

#include "strata/artifact/pack.hpp"
#if defined(STRATA_PACK_TEST_LAYOUT)
#include "ggml.h"
#include "strata/kernels/cpu/expert_layout.hpp"
#endif

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace P = strata::pack;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-pack-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

std::string read_all(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}
void patch(const fs::path& p, uint64_t at, const void* data, size_t n) {
    std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
    f.seekp((std::streamoff) at);
    f.write((const char*) data, (std::streamsize) n);
}
float f_of(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}

// ---- 1. arithmetic -------------------------------------------------------------------------------------------
void test_sha256() {
    std::printf("SHA-256 (FIPS 180-4 vectors)\n");
    auto h = [](const std::string& s) { return P::sha256_hex((const uint8_t*) s.data(), s.size()); };
    check(h("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "empty");
    check(h("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc");
    check(h("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "the 448-bit message (two blocks)");
    P::Sha256 s;
    const std::string a(1000, 'a');
    for (int i = 0; i < 1000; ++i) s.update((const uint8_t*) a.data(), a.size());
    check(s.hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "one million 'a', fed in pieces");
}

/// BF16 by search: the two BF16 values around x (truncation and the next one out), the nearer in double, ties to
/// the even code.  Independent of fp32_to_bf16_rne's carry trick.
uint16_t bf16_by_search(float x) {
    const uint16_t lo = (uint16_t) (P::f32_bits(x) >> 16), hi = (uint16_t) (lo + 1);
    const double dl = std::fabs((double) x - (double) strata::bf16_to_fp32(lo));
    const double dh = std::fabs((double) strata::bf16_to_fp32(hi) - (double) x);
    if (dl < dh) return lo;
    if (dh < dl) return hi;
    return (lo & 1) ? hi : lo;
}

void test_bf16() {
    std::printf("BF16 round-to-nearest-even\n");
    int bad = 0, n = 0;
    for (int i = 0; i < 2000000; ++i) {
        uint32_t u = rnd() << 16 | (rnd() & 0xffffu);
        if (i % 3 == 0) u = (u & 0xffff0000u) | 0x8000u;         // exact ties, a third of the time
        if ((u & 0x7f800000u) == 0x7f800000u) continue;          // not finite: refused before rounding
        if ((u & 0x7fffffffu) >= 0x7f7f8000u) continue;          // rounds up to infinity: no finite "hi" to compare
        const float x = f_of(u);
        ++n;
        if (P::fp32_to_bf16_rne(x) != bf16_by_search(x)) ++bad;
    }
    check(bad == 0, std::to_string(n) + " finite values (a third exact ties) against the search: " + std::to_string(bad) + " differ");
    check(P::fp32_to_bf16_rne(f_of(0x3f808000u)) == 0x3f80 && P::fp32_to_bf16_rne(f_of(0x3f818000u)) == 0x3f82,
          "ties go to the even code: 0x3f808000 -> 0x3f80, 0x3f818000 -> 0x3f82");
    check(P::fp32_to_bf16_rne(f_of(0xbf808001u)) == 0xbf81, "just past a tie, negative: 0xbf808001 -> 0xbf81");
}

std::vector<std::pair<double, uint16_t>> all_halves() {
    std::vector<std::pair<double, uint16_t>> v;
    for (uint32_t h = 0; h < 0x7c00u; ++h) v.push_back({(double) strata::fp16_to_fp32((uint16_t) h), (uint16_t) h});
    return v;   // ascending: the positive finite halves in code order
}
/// F16 by search: binary search over every finite positive half, the nearer in double, ties to the even code,
/// 65520 and up to infinity.  Independent of fp32_to_fp16_rne's bit manipulation.
uint16_t fp16_by_search(float x, const std::vector<std::pair<double, uint16_t>>& hs) {
    const uint16_t sign = (P::f32_bits(x) >> 31) ? 0x8000 : 0;
    const double a = std::fabs((double) x);
    if (a >= 65520.0) return sign | 0x7c00;
    size_t lo = 0, hi = hs.size() - 1;
    while (hi - lo > 1) {
        const size_t mid = (lo + hi) / 2;
        (hs[mid].first <= a ? lo : hi) = mid;
    }
    if (a >= hs[hi].first) lo = hi;
    if (lo + 1 >= hs.size() || hs[lo].first == a) return sign | hs[lo].second;
    const double dl = a - hs[lo].first, dh = hs[lo + 1].first - a;
    if (dl < dh) return sign | hs[lo].second;
    if (dh < dl) return sign | hs[lo + 1].second;
    return sign | ((hs[lo].second & 1) ? hs[lo + 1].second : hs[lo].second);
}

void test_fp16() {
    std::printf("F16 round-to-nearest-even\n");
    const auto hs = all_halves();
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000u; ++h) {
        if ((h & 0x7c00u) == 0x7c00u) continue;
        if (P::fp32_to_fp16_rne(strata::fp16_to_fp32((uint16_t) h)) != h) ++bad;
    }
    check(bad == 0, "every finite half (both signs) converts back to itself: " + std::to_string(bad) + " differ");
    bad = 0;
    int n = 0;
    for (size_t i = 0; i + 1 < hs.size(); ++i) {
        const float mid = (float) ((hs[i].first + hs[i + 1].first) / 2);   // 12 significant bits: exact in float
        for (const float x : {mid, std::nextafter(mid, 0.0f), std::nextafter(mid, 1e9f), -mid}) {
            ++n;
            if (P::fp32_to_fp16_rne(x) != fp16_by_search(x, hs)) ++bad;
        }
    }
    check(bad == 0, std::to_string(n) + " midpoints between neighbouring halves and their float neighbours: " +
                        std::to_string(bad) + " differ");
    bad = 0;
    n = 0;
    for (int i = 0; i < 1000000; ++i) {
        const int e = (int) (rnd() % 48) - 30;   // 2^-30 .. 2^17: zero, subnormals, normals, overflow
        const float x = std::ldexp(1.0f + (float) (rnd() & 0x7fffffu) / 8388608.0f, e) * ((rnd() & 1) ? -1.0f : 1.0f);
        ++n;
        if (P::fp32_to_fp16_rne(x) != fp16_by_search(x, hs)) ++bad;
    }
    check(bad == 0, std::to_string(n) + " random values from 2^-30 to 2^17 against the search: " + std::to_string(bad) + " differ");
    check(P::fp32_to_fp16_rne(65519.996f) == 0x7bff && P::fp32_to_fp16_rne(65520.0f) == 0x7c00,
          "65519.996 -> 65504, 65520 -> infinity");
    check(P::fp32_to_fp16_rne(std::ldexp(1.0f, -25)) == 0 &&
              P::fp32_to_fp16_rne(std::nextafter(std::ldexp(1.0f, -25), 1.0f)) == 1,
          "2^-25 (a tie with zero) -> 0, the float after it -> the smallest subnormal");
}

#if defined(STRATA_PACK_TEST_LAYOUT)
/// The three conversions against ggml itself (the pinned submodule), bit for bit.
void test_against_ggml() {
    std::printf("against ggml (the pinned submodule)\n");
    std::vector<uint8_t> blocks(34 * 4096);
    for (size_t b = 0; b < 4096; ++b) {
        uint16_t d = (uint16_t) (rnd() & 0x7bffu);                     // any finite scale, both signs below
        if (rnd() & 1) d |= 0x8000u;
        std::memcpy(&blocks[34 * b], &d, 2);
        for (int j = 0; j < 32; ++j) blocks[34 * b + 2 + (size_t) j] = (uint8_t) rnd();
    }
    std::vector<float> mine, want(32 * 4096);
    P::values_f32(blocks.data(), P::kQ8_0, want.size(), mine);
    ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(blocks.data(), want.data(), (int64_t) want.size());
    check(std::memcmp(mine.data(), want.data(), want.size() * 4) == 0, "Q8_0: 131072 values, bit for bit with ggml's to_float");
    int bad_b = 0, bad_h = 0, n = 0;
    for (int i = 0; i < 1000000; ++i) {
        const uint32_t u = rnd() << 16 | (rnd() & 0xffffu);
        if ((u & 0x7f800000u) == 0x7f800000u) continue;
        const float x = f_of(u);
        ++n;
        if (P::fp32_to_bf16_rne(x) != ggml_fp32_to_bf16(x).bits) ++bad_b;
        if (std::fabs(x) < 70000.0f && P::fp32_to_fp16_rne(x) != ggml_fp32_to_fp16(x)) ++bad_h;
    }
    check(bad_b == 0, std::to_string(n) + " finite floats to BF16, against ggml_fp32_to_bf16: " + std::to_string(bad_b) + " differ");
    check(bad_h == 0, "... those under 70000 to F16, against ggml_fp32_to_fp16: " + std::to_string(bad_h) + " differ");
}
#endif

// ---- 2. convert() ---------------------------------------------------------------------------------------------
std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}
/// Q8_0 blocks: block b has scale d_bits[b] and codes (j - 16 + b) for j in 0..31.
std::vector<uint8_t> q8_blocks(const std::vector<uint16_t>& d_bits) {
    std::vector<uint8_t> b(34 * d_bits.size());
    for (size_t k = 0; k < d_bits.size(); ++k) {
        std::memcpy(&b[34 * k], &d_bits[k], 2);
        for (int j = 0; j < 32; ++j) b[34 * k + 2 + (size_t) j] = (uint8_t) (int8_t) (j - 16 + (int) k);
    }
    return b;
}

void test_convert() {
    std::printf("convert(): the FORM paths\n");
    {   // a router whose F32 values are BF16's: exact, by default
        std::vector<float> v;
        for (int i = 0; i < 64; ++i) v.push_back(f_of(((uint32_t) (0x3c00 + i * 37) << 16) ^ (i % 2 ? 0x80000000u : 0)));
        const auto raw = f32_bytes(v);
        const P::Converted c = P::convert("blk.3.ffn_gate_inp.weight", 0, raw.data(), raw.size(), v.size(), false);
        bool same = c.error.empty() && c.data.size() == 128;
        for (size_t i = 0; same && i < v.size(); ++i) same = strata::read_u16(&c.data[2 * i]) == (uint16_t) (P::f32_bits(v[i]) >> 16);
        check(same && c.kind == 4 && c.dst_bytes == 128 && c.rec.exact && c.converted,
              "F32 router, BF16 values: kind 4, the high halves, exact, without --compat-bf16");
    }
    {   // F32 values that are not BF16's: refused, then rounded with the flag
        std::vector<float> v = {0.1f, -0.2f, 3.14159f, 1e-3f};
        const auto raw = f32_bytes(v);
        const P::Converted no = P::convert("blk.0.ssm_alpha.weight", 0, raw.data(), raw.size(), v.size(), false);
        check(no.error.find("F32 with values that are not BF16") != std::string::npos &&
                  no.error.find("--compat-bf16") != std::string::npos,
              "F32 not BF16, no flag: refused, naming --compat-bf16");
        const P::Converted yes = P::convert("blk.0.ssm_alpha.weight", 0, raw.data(), raw.size(), v.size(), true);
        bool same = yes.error.empty();
        for (size_t i = 0; same && i < v.size(); ++i) same = strata::read_u16(&yes.data[2 * i]) == bf16_by_search(v[i]);
        check(same && yes.kind == 4 && !yes.rec.exact && yes.rec.max_abs_err > 0 &&
                  yes.rec.method == "f32->bf16 round-to-nearest-even (--compat-bf16)",
              "with --compat-bf16: rounded as the search rounds, recorded as not exact");
        std::vector<float> inf = {1.0f, INFINITY};
        const auto rinf = f32_bytes(inf);
        check(!P::convert("blk.0.ssm_beta.weight", 0, rinf.data(), rinf.size(), 2, true).error.empty(),
              "a non-finite value: refused even with --compat-bf16");
    }
    {   // Q8_0 hyper-connection projection
        const auto raw = q8_blocks({0x3800 /* 0.5 */, 0x2e66 /* ~0.1 */});
        const P::Converted no = P::convert("blk.7.hc_ffn_up.weight", 8, raw.data(), raw.size(), 64, false);
        check(no.error.find("requires BF16") != std::string::npos, "Q8_0 projection, no flag: refused");
        const P::Converted yes = P::convert("blk.7.hc_ffn_up.weight", 8, raw.data(), raw.size(), 64, true);
        bool same = yes.error.empty() && yes.data.size() == 128;
        for (int b = 0; same && b < 2; ++b)
            for (int j = 0; same && j < 32; ++j) {
                const float d = strata::fp16_to_fp32(b == 0 ? 0x3800 : 0x2e66);
                const float val = (float) (j - 16 + b) * d;
                same = strata::read_u16(&yes.data[2 * (32 * b + j)]) == bf16_by_search(val);
            }
        check(same && yes.kind == 4 && !yes.rec.exact &&
                  yes.rec.method == "dequantize->bf16 round-to-nearest-even (--compat-bf16)",
              "Q8_0 with --compat-bf16: d * q, rounded to BF16");
        const std::vector<uint8_t> q6(210 * 1, 0);
        const P::Converted k6 = P::convert("blk.7.hc_ffn_up.weight", 14, q6.data(), q6.size(), 256, true);
        check(k6.error.empty() && k6.kind == 4 && k6.data.size() == 512, "Q6_K with --compat-bf16: dequantized to BF16");
        const std::vector<uint8_t> mxfp4(17 * 1, 0);
        const P::Converted u39 = P::convert("blk.7.hc_ffn_up.weight", 39, mxfp4.data(), mxfp4.size(), 32, true);
        check(u39.error.find("does not dequantize") != std::string::npos, "unsupported quant where BF16 is read: refused, not guessed");
    }
    {   // the PLE convolution: F32 kept, narrowed by the loader
        std::vector<float> v = {0.5f, -0.25f, 0.1f, 1.0f};
        const auto raw = f32_bytes(v);
        const P::Converted c = P::convert("blk.1.ple_conv1d.weight", 0, raw.data(), raw.size(), 4, false);
        check(c.error.empty() && c.kind == 3 && c.data == raw && c.dst_bytes == 8 && !c.rec.exact && c.rec.dst_type == "F16",
              "ple_conv1d F32: kind 3, the F32 bytes as stored, 2 bytes each in the arena");
        std::vector<float> big = {1.0f, 70000.0f};
        const auto rb = f32_bytes(big);
        check(P::convert("blk.1.ple_conv1d.weight", 0, rb.data(), rb.size(), 2, false).error.find("beyond F16") !=
                  std::string::npos,
              "a value past F16's range: refused");
    }
    {   // as stored
        std::vector<float> v = {1.5f, 2.5f};
        const auto raw = f32_bytes(v);
        const P::Converted n = P::convert("blk.4.attn_q_norm.weight", 0, raw.data(), raw.size(), 2, false);
        check(n.error.empty() && n.kind == 2 && n.data == raw && !n.converted, "a norm, F32: kind 2, as stored, not recorded");
        const std::vector<uint8_t> bf = {0x80, 0x3f, 0x00, 0x40};
        const P::Converted k = P::convert("blk.4.indexer.k_proj.weight", 30, bf.data(), 4, 2, false);
        check(k.error.empty() && k.kind == 4 && k.data == bf && !k.converted, "the indexer projection, BF16: kind 4, as stored");
        const P::Converted o = P::convert("blk.4.something_new.weight", 0, raw.data(), raw.size(), 2, false);
        check(o.error.empty() && o.kind == 2 && o.data == raw, "a float tensor FORM does not name: as stored");
    }
    check(P::role_of("blk.12.hc_attn_down.weight") == "hc_attn_down.weight" && P::role_of("output_hc_up.weight") == "output_hc_up.weight" &&
              P::role_of("blk.x.y") == "blk.x.y",
          "role_of strips blk.N. and nothing else");
}

// ---- 3. make_pack() ----------------------------------------------------------------------------------------------
constexpr uint32_t F32 = 0, Q8_0 = 8, Q6_K = 14, IQ3_XXS = 18, IQ4_NL = 20, BF16 = 30;

struct Model {
    std::vector<fs::path> shard;
    std::vector<fixture::Written> w;
    std::vector<std::vector<fixture::Tensor>> ts;
    uint64_t offset_of(size_t s, const std::string& name) const {
        for (size_t i = 0; i < ts[s].size(); ++i)
            if (ts[s][i].name == name) return w[s].data_start + w[s].offsets[i];
        return ~0ull;
    }
};

std::string shard_name(int i) {
    char b[64];
    std::snprintf(b, sizeof b, "Mini-Flash-Next-UD-IQ3_XXS-%05d-of-00003.gguf", i);
    return b;
}

Model write_model(const fs::path& dir, const std::string& arch = "qwen4exp", uint64_t cut3 = 0) {
    Model m;
    m.ts.resize(3);
    m.ts[1] = {{"blk.0.ffn_gate_inp.weight", {2560, 2}, F32, 1},
               {"blk.0.ffn_gate_exps.weight", {2560, 640, 2}, IQ3_XXS, 2},
               {"blk.0.ffn_up_exps.weight", {2560, 640, 2}, IQ3_XXS, 3},
               {"blk.0.ffn_down_exps.weight", {640, 2560, 2}, IQ4_NL, 4},
               {"blk.0.hc_attn_down.weight", {64, 4}, Q8_0, 5},
               {"blk.0.attn_q.weight", {256, 4}, Q6_K, 6},
               {"blk.0.attn_q_norm.weight", {256}, F32, 7},
               {"blk.0.indexer.k_proj.weight", {64, 2}, BF16, 8},
               {"blk.1.ple_conv1d.weight", {4, 64}, F32, 9},
               {"blk.1.ple_key.weight", {64, 4}, Q8_0, 10},
               {"blk.1.ffn_gate_inp.weight", {2560, 2}, F32, 11},
               {"blk.1.ffn_down_exps.weight", {640, 2560, 2}, IQ4_NL, 12},
               {"token_embd.weight", {256, 8}, Q6_K, 13}};
    m.ts[2] = {{"blk.1.ffn_gate_exps.weight", {2560, 640, 2}, IQ3_XXS, 14},
               {"blk.1.ffn_up_exps.weight", {2560, 640, 2}, IQ3_XXS, 15},
               {"per_layer_token_embd.weight", {160, 4}, IQ4_NL, 16},
               {"blk.1.ssm_alpha.weight", {64, 2}, F32, 17}};
    const uint64_t total = m.ts[1].size() + m.ts[2].size();
    for (int i = 0; i < 3; ++i) {
        std::vector<fixture::Kv> kv;
        if (i == 0) kv.push_back(fixture::str("general.architecture", arch));
        for (const auto& k : fixture::split_keys((uint64_t) i, 3, total)) kv.push_back(k);
        m.shard.push_back(dir / shard_name(i + 1));
        m.w.push_back(fixture::write(m.shard.back(), kv, m.ts[(size_t) i], i == 2 ? cut3 : 0));
    }
    // the floats the packer converts or copies get values it can take; quantized payloads keep the pattern
    auto put_f32 = [&](size_t s, const std::string& n, const std::vector<float>& v) {
        patch(m.shard[s], m.offset_of(s, n), v.data(), v.size() * 4);
    };
    std::vector<float> router(2560 * 2), alpha(128), conv(256), norm(256);
    for (size_t i = 0; i < router.size(); ++i) router[i] = f_of(((uint32_t) (0x3c00 + (i * 7) % 900)) << 16);
    for (size_t i = 0; i < alpha.size(); ++i) alpha[i] = 0.001f * (float) (i + 1);
    for (size_t i = 0; i < conv.size(); ++i) conv[i] = 0.01f * (float) i - 1.0f;
    for (size_t i = 0; i < norm.size(); ++i) norm[i] = 1.0f + 0.5f * (float) (i % 3);
    put_f32(1, "blk.0.ffn_gate_inp.weight", router);
    put_f32(1, "blk.1.ffn_gate_inp.weight", router);
    put_f32(1, "blk.1.ple_conv1d.weight", conv);
    put_f32(1, "blk.0.attn_q_norm.weight", norm);
    if (cut3 == 0) put_f32(2, "blk.1.ssm_alpha.weight", alpha);
    const auto q8 = q8_blocks({0x3800, 0x2e66, 0x3c00, 0x3400, 0x2e66, 0x3800, 0x3c00, 0x3400});
    patch(m.shard[1], m.offset_of(1, "blk.0.hc_attn_down.weight"), q8.data(), q8.size());
    return m;
}

struct Row {
    std::string name;
    int file = 0, kind = 0, code_bits = 0, code_bias = 0, group = 0, codebook = 0, has_offset = 0, sfp16 = 0, act = 0;
    uint64_t src_off = 0, src_bytes = 0, dst_off = 0, dst_bytes = 0, codes = 0, scales = 0, offb = 0;
    int64_t ne0 = 0, ne1 = 0;
};
/// index.txt read with WeightTable::load's own format string (src/core/weights.cpp): 19 fields or the row is refused.
bool read_index(const fs::path& p, std::vector<Row>& rows, uint64_t& pool, int& align, int& tensors) {
    std::FILE* f = std::fopen(p.string().c_str(), "rb");
    if (!f) return false;
    char line[1024];
    bool ok = true;
    pool = 0;
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#') {
            unsigned long long pl = 0;
            if (std::sscanf(line, "# align %d pool %llu tensors %d", &align, &pl, &tensors) == 3) pool = pl;
            continue;
        }
        Row r;
        char name[256] = {0};
        const int n = std::sscanf(line,
                                  "%255s %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNd64 " %" SCNd64 " %d %d %d %d %d %" SCNu64 " %" SCNu64 " %" SCNu64 " %d %d",
                                  name, &r.file, &r.kind, &r.src_off, &r.src_bytes, &r.dst_off, &r.dst_bytes, &r.ne0, &r.ne1,
                                  &r.code_bits, &r.code_bias, &r.group, &r.codebook, &r.has_offset, &r.codes, &r.scales,
                                  &r.offb, &r.sfp16, &r.act);
        if (n != 19) ok = false;
        r.name = name;
        rows.push_back(r);
    }
    std::fclose(f);
    return ok;
}

void test_make_pack() {
    std::printf("make_pack(): a 3-shard qwen4exp model in miniature\n");
    TempDir t;
    const fs::path mdir = t.path / "model";
    fs::create_directories(mdir);
    const Model m = write_model(mdir);
    std::string log, err;

    // without --compat-bf16: refused, nothing written
    P::Options o{m.shard[0].string(), (t.path / "pack-noflag").string(), false};
    const bool noflag = P::make_pack(o, log, err);
    check(!noflag && err.find("blk.0.hc_attn_down.weight is Q8_0, but the engine requires BF16; use --compat-bf16") != std::string::npos,
          "without --compat-bf16: refused, naming the Q8_0 projection");
    check(!fs::exists(t.path / "pack-noflag" / "index.txt") && !fs::exists(t.path / "pack-noflag" / "dense.bin") &&
              !fs::exists(t.path / "pack-noflag" / "native_experts.txt") && !fs::exists(t.path / "pack-noflag" / "dense.bin.tmp"),
          "... and no pack file was written");

    // with it
    const fs::path pk = t.path / "pack";
    log.clear();
    err.clear();
    o = {m.shard[0].string(), pk.string(), true};
    const bool ok = P::make_pack(o, log, err);
    check(ok, "with --compat-bf16: packed" + (ok ? std::string() : ": " + err));
    if (!ok) return;
    std::vector<Row> rows;
    uint64_t pool = 0;
    int align = 0, tensors = 0;
    check(read_index(pk / "index.txt", rows, pool, align, tensors), "every index row has the 19 fields WeightTable::load reads");
    const std::vector<std::string> want = {"blk.0.ffn_gate_inp.weight", "blk.0.hc_attn_down.weight", "blk.0.attn_q.weight",
                                           "blk.0.attn_q_norm.weight", "blk.0.indexer.k_proj.weight", "blk.1.ple_conv1d.weight",
                                           "blk.1.ple_key.weight", "blk.1.ffn_gate_inp.weight", "token_embd.weight",
                                           "blk.1.ssm_alpha.weight"};
    std::vector<std::string> got;
    for (const Row& r : rows) got.push_back(r.name);
    check(got == want, "the rows: every non-expert tensor in shard and file order, the PLE table left out");
    check(align == 64 && tensors == (int) rows.size(), "header: align 64, the row count");
    std::map<std::string, Row> by;
    for (const Row& r : rows) by[r.name] = r;
    bool native_ok = true;
    for (const char* n : {"blk.0.attn_q.weight", "blk.1.ple_key.weight", "token_embd.weight"}) {
        const Row& r = by[n];
        native_ok = native_ok && r.kind == 0 && r.src_bytes == 0 && r.dst_bytes == 0 && r.code_bits == 8 && r.group == 32;
    }
    check(native_ok, "served from the GGUF (Q6_K attention and embedding, the Q8_0 PLE key): shape-only rows");
    check(by["blk.0.attn_q.weight"].ne0 == 256 && by["blk.0.attn_q.weight"].ne1 == 4 && by["blk.0.attn_q_norm.weight"].ne1 == 0,
          "ne0/ne1 from the GGUF shape, ne1 0 for a vector");
    uint64_t at_src = 0, at_dst = 0;
    bool offs = true;
    for (const Row& r : rows) {
        offs = offs && r.dst_off == at_dst;
        at_dst += (r.dst_bytes + 63) / 64 * 64;
        if (r.src_bytes) {
            offs = offs && r.src_off == at_src;
            at_src += (r.src_bytes + 63) / 64 * 64;
        }
    }
    check(offs && pool == at_dst, "src_off and dst_off at 64-byte steps, pool = the arena they add up to");
    check(fs::file_size(pk / "dense.bin") == at_src, "dense.bin holds exactly the packed rows");
    const std::string dense = read_all(pk / "dense.bin");
    const std::string s2 = read_all(m.shard[1]);
    auto dense_at = [&](const std::string& n) { return dense.substr((size_t) by[n].src_off, (size_t) by[n].src_bytes); };
    auto gguf_at = [&](size_t s, const std::string& n, size_t len) {
        const std::string all = s == 1 ? s2 : read_all(m.shard[s]);
        return all.substr((size_t) m.offset_of(s, n), len);
    };
    {
        const Row& r = by["blk.0.ffn_gate_inp.weight"];
        const std::string raw = gguf_at(1, r.name, 2560 * 2 * 4), d = dense_at(r.name);
        bool same = r.kind == 4 && r.src_bytes == 10240 && r.dst_bytes == 10240 && d.size() == 10240;
        for (size_t i = 0; same && i < 5120; ++i) same = d.compare(2 * i, 2, raw, 4 * i + 2, 2) == 0;
        check(same, "the router: kind 4, the high half of each F32");
    }
    {
        const Row& r = by["blk.0.hc_attn_down.weight"];
        const std::string raw = gguf_at(1, r.name, 8 * 34), d = dense_at(r.name);
        std::vector<float> v;
        P::values_f32((const uint8_t*) raw.data(), Q8_0, 256, v);
        bool same = r.kind == 4 && d.size() == 512;
        for (size_t i = 0; same && i < 256; ++i) same = strata::read_u16((const uint8_t*) d.data() + 2 * i) == bf16_by_search(v[i]);
        check(same, "the Q8_0 projection: kind 4, d * q rounded to BF16");
    }
    {
        const Row& r = by["blk.1.ple_conv1d.weight"];
        check(r.kind == 3 && r.src_bytes == 1024 && r.dst_bytes == 512 && dense_at(r.name) == gguf_at(1, r.name, 1024),
              "the PLE convolution: kind 3, its F32 bytes, 512 in the arena");
        const Row& q = by["blk.0.attn_q_norm.weight"];
        check(q.kind == 2 && dense_at(q.name) == gguf_at(1, q.name, 1024), "the norm: kind 2, as stored");
        const Row& k = by["blk.0.indexer.k_proj.weight"];
        check(k.kind == 4 && dense_at(k.name) == gguf_at(1, k.name, 256), "the indexer projection: kind 4, the BF16 as stored");
        const Row& a = by["blk.1.ssm_alpha.weight"];
        check(a.kind == 4 && a.dst_bytes == 256, "a tensor of shard 3 (ssm_alpha, F32 not BF16): kind 4, rounded");
    }
    // native_experts.txt
    const std::string ne = read_all(pk / "native_experts.txt");
    std::istringstream ns(ne);
    std::string head, l0, l1, extra;
    std::getline(ns, head);
    std::getline(ns, l0);
    std::getline(ns, l1);
    const bool more = (bool) std::getline(ns, extra);
    check(head.rfind("# strata native experts v4:", 0) == 0 && head.find("(n_expert 2, total 8704000;") != std::string::npos &&
              head.find(shard_name(1)) != std::string::npos,
          "native_experts.txt: v4 (a layer split across shards), n_expert 2, total 2 x 2 x 2176000, shard 1 named");
    const std::string s2n = shard_name(2), s3n = shard_name(3);
    const std::string w0 = "0 18 20 0 2176000 " + std::to_string(m.offset_of(1, "blk.0.ffn_gate_exps.weight")) + " " +
                           std::to_string(m.offset_of(1, "blk.0.ffn_up_exps.weight")) + " " +
                           std::to_string(m.offset_of(1, "blk.0.ffn_down_exps.weight")) + " " + s2n;
    const std::string w1 = "1 18 20 4352000 2176000 " + std::to_string(m.offset_of(2, "blk.1.ffn_gate_exps.weight")) + " " +
                           std::to_string(m.offset_of(2, "blk.1.ffn_up_exps.weight")) + " " +
                           std::to_string(m.offset_of(1, "blk.1.ffn_down_exps.weight")) + " " + s3n + "," + s3n + "," + s2n;
    check(l0 == w0, "layer 0: IQ3_XXS/IQ4_NL, blob 2176000, absolute offsets in shard 2, one shard name");
    check(l1 == w1, "layer 1: its offsets in their own shards, the per-role column gate,up,down");
    check(!more, "nothing after the last layer");
    const std::string conv = read_all(pk / "conversions.json");
    const std::string sha = P::sha256_hex((const uint8_t*) gguf_at(1, "blk.0.hc_attn_down.weight", 272).data(), 272);
    check(conv.find("\"tool\": \"strata-pack\"") != std::string::npos && conv.find(sha) != std::string::npos &&
              conv.find("\"compat_bf16\": true") != std::string::npos,
          "conversions.json: the tool, the flag, each source's SHA-256");
    check(fs::exists(pk / "compat-bf16.json") && read_all(pk / "compat-bf16.json").find("blk.0.hc_attn_down.weight") != std::string::npos,
          "compat-bf16.json lists the rounded tensors");
    // a second run, elsewhere: the same bytes
    const fs::path pk2 = t.path / "pack2";
    o = {m.shard[0].string(), pk2.string(), true};
    check(P::make_pack(o, log, err) && read_all(pk / "index.txt") == read_all(pk2 / "index.txt") &&
              read_all(pk / "dense.bin") == read_all(pk2 / "dense.bin") &&
              read_all(pk / "native_experts.txt") == read_all(pk2 / "native_experts.txt") &&
              read_all(pk / "conversions.json") == read_all(pk2 / "conversions.json"),
          "a second run writes the same bytes");
    // ... and over the first: replaced, not appended
    o = {m.shard[0].string(), pk.string(), true};
    check(P::make_pack(o, log, err) && read_all(pk / "dense.bin") == read_all(pk2 / "dense.bin") &&
              !fs::exists(pk / "dense.bin.tmp") && !fs::exists(pk / "native_experts.txt.tmp"),
          "packing into an existing pack replaces it and leaves no temporary file");
#if defined(STRATA_PACK_TEST_LAYOUT)
    {
        namespace K = strata::kernels::cpu;
        std::string lerr;
        const bool lok = K::expert_layout_load(pk.string(), 2, 512, lerr);
        const K::ExpertLayout& L = K::expert_layout();
        check(lok, "the engine's expert_layout_load reads it" + (lok ? std::string() : ": " + lerr));
        check(lok && L.native && L.version == 4 && L.n_expert == 2 && L.total == 8704000 && L.bytes[0] == 2176000 &&
                  L.offset[1] == 4352000,
              "... v4, n_expert 2 from the header, the blob size its formats make, layer 1 at 4352000");
        check(lok && L.gguf_file.size() == 6 && L.gguf_file[3] == s3n && L.gguf_file[4] == s3n && L.gguf_file[5] == s2n &&
                  L.gguf_off[5] == m.offset_of(1, "blk.1.ffn_down_exps.weight"),
              "... layer 1's roles in their own shards, at their own offsets");
    }
#endif
    // refusals
    {
        std::string e;
        P::Options s{m.shard[1].string(), (t.path / "r1").string(), true};
        check(!P::make_pack(s, log, e) && e.find("not the model's shard 1") != std::string::npos, "shard 2 as --gguf: refused");
        const fs::path od = t.path / "r2";
        fs::create_directories(od);
        { std::ofstream(od / "experts.bin") << "x"; }
        s = {m.shard[0].string(), od.string(), true};
        e.clear();
        check(!P::make_pack(s, log, e) && e.find("experts.bin") != std::string::npos && !fs::exists(od / "index.txt"),
              "an experts.bin in the pack directory: refused, nothing written");
    }
    {
        TempDir t2;
        write_model(t2.path, "qwen35moe");
        std::string e;
        P::Options s{(t2.path / shard_name(1)).string(), (t2.path / "p").string(), true};
        check(!P::make_pack(s, log, e) && e.find("qwen4exp") != std::string::npos, "another architecture: refused");
    }
    {
        TempDir t3;
        write_model(t3.path);
        fs::remove(t3.path / shard_name(3));
        std::string e;
        P::Options s{(t3.path / shard_name(1)).string(), (t3.path / "p").string(), true};
        check(!P::make_pack(s, log, e) && e.find("missing model shard") != std::string::npos, "a missing shard: refused, named");
    }
    {
        TempDir t4;
        write_model(t4.path, "qwen4exp", 100);
        std::string e;
        P::Options s{(t4.path / shard_name(1)).string(), (t4.path / "p").string(), true};
        check(!P::make_pack(s, log, e) && e.find("truncated") != std::string::npos && !fs::exists(t4.path / "p" / "index.txt"),
              "a truncated shard: refused before anything is written");
    }
}
}  // namespace

int main() {
    test_sha256();
    test_bf16();
    test_fp16();
#if defined(STRATA_PACK_TEST_LAYOUT)
    test_against_ggml();
#endif
    test_convert();
    test_make_pack();
    if (g_fail) {
        std::printf("pack_test: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("pack_test: all checks passed\n");
    return 0;
}
