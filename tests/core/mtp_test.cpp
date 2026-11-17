// tests/core/mtp_test.cpp - strata-mtp (include/strata/artifact/mtp_rt.hpp) on synthetic data: no model, no GPU.
//
// 1. The arithmetic, each against an independent formulation: the Q2_0 scale search (every code the nearest level
//    of the stored scale; the stored scale one of the 17 candidates, rounded to fp16; no candidate fits better, each
//    candidate's error found by trying all four levels; never worse than ggml's d = amax), an exact Q2_0 block, and
//    ggml's Q8_0 reference rounding on hand-made ties.
// 2. One expert's blob, read back at offsets written out from include/strata/kernels/cpu/expert.hpp's formulas.
// 3. make_rt() on a draft layer in miniature (qwen4exp, blk.1 of 2, real types: Q4_K, Q5_0, Q6_K, Q8_0, F32): the
//    26 lines of dense.txt as the engine parses them (src/core/mtp.cpp), their alignment, kinds and shapes, the
//    values against their sources, eh_proj's halves either way round, the pre-fc norms either way, experts.bin's
//    placement, the same bytes from one thread and from two; then the refusals, with nothing written.
// 4. With STRATA_MTP_TEST_LAYOUT (built beside the CPU expert kernel and ggml): the geometry equal to the engine's,
//    each dequantizer bit for bit with ggml's to_float, and one expert of the real geometry run through the engine's
//    own scalar expert kernel (s2_expert_scalar) against a double reference from the same Q2_0 values.
#include "gguf_fixture.hpp"

#include "strata/artifact/mtp_rt.hpp"
#if defined(STRATA_MTP_TEST_LAYOUT)
#include "ggml.h"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#if !defined(_WIN32)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace M = strata::mtp;
namespace P = strata::pack;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-mtp-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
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

uint64_t g_rng = 0x2545f4914f6cdd1dull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (uint32_t) (g_rng >> 16);
}
float uni() { return (float) (rnd() & 0xffffffu) / 16777216.0f; }   // [0, 1)
float gauss() {                                                     // Irwin-Hall: near enough for weights
    float s = 0;
    for (int i = 0; i < 12; ++i) s += uni();
    return s - 6.0f;
}

// ---- 1. arithmetic -------------------------------------------------------------------------------------------
/// The least squared error of the grid {-d, 0, d, 2d} over x, each value at its nearest level (all four tried).
double grid_error(const float* x, float d) {
    double e = 0;
    for (int i = 0; i < 64; ++i) {
        double best = INFINITY;
        for (int q = -1; q <= 2; ++q) best = std::min(best, std::pow((double) q * d - (double) x[i], 2));
        e += best;
    }
    return e;
}

void test_q2_0() {
    std::printf("Q2_0: the scale search of tools/mtp_pack.py\n");
    // an exact block: values on the grid of d = 0.5 (the first candidate) fit with no error
    {
        float x[64];
        const float pat[4] = {1.0f, 0.5f, 0.0f, -0.5f};
        for (int i = 0; i < 64; ++i) x[i] = pat[i % 4];
        uint8_t b[18];
        const bool ok = M::q2_0_block(x, b);
        bool bytes = b[0] == 0x00 && b[1] == 0x38;   // fp16 0.5
        for (int i = 2; i < 18; ++i) bytes = bytes && b[i] == 0x1b;   // codes 3, 2, 1, 0 from the low bits
        check(ok && bytes, "{1, 0.5, 0, -0.5} x 16: d = 0.5 (amax / 2, the +2 level used), every code byte 0x1b");
    }
    {
        float x[64] = {};
        uint8_t b[18];
        bool ok = M::q2_0_block(x, b) && b[0] == 0 && b[1] == 0;
        for (int i = 2; i < 18; ++i) ok = ok && b[i] == 0x55;   // code 1 (zero) four times
        check(ok, "a block of zeros: d = 0, every code 1");
        x[7] = NAN;
        check(!M::q2_0_block(x, b), "a NaN: refused");
        x[7] = INFINITY;
        check(!M::q2_0_block(x, b), "an infinity: refused");
    }
    int nearest_bad = 0, candidate_bad = 0, optimal_bad = 0, ggml_worse = 0, better_than_ggml = 0, plus2 = 0;
    const int blocks = 4000;
    for (int n = 0; n < blocks; ++n) {
        float x[64];
        const int kind = n % 4;
        for (int i = 0; i < 64; ++i) {
            float v = gauss() * 0.02f;
            if (kind == 1) v = std::fabs(v) * (i % 2 ? 1.0f : -0.3f);   // lopsided
            if (kind == 2 && i == (n % 64)) v *= 12.0f;                // one outlier
            if (kind == 3) v = uni() * 0.1f - 0.03f;                   // uniform, shifted
            x[i] = v;
        }
        uint8_t b[18];
        if (!M::q2_0_block(x, b)) { ++candidate_bad; continue; }
        const uint16_t d16 = (uint16_t) (b[0] | (b[1] << 8));
        const float d = strata::fp16_to_fp32(d16);
        // every code is a nearest level of the stored d
        for (int i = 0; i < 64; ++i) {
            const int q = ((b[2 + i / 4] >> (2 * (i % 4))) & 3) - 1;
            if (q == 2) ++plus2;
            const double mine = std::fabs((double) q * d - x[i]);
            for (int r = -1; r <= 2; ++r)
                if (std::fabs((double) r * d - x[i]) < mine - 1e-6 * d) { ++nearest_bad; break; }
        }
        // the stored d is a candidate, rounded; no candidate fits better (to float32's precision)
        float amax = 0;
        for (float v : x) amax = std::max(amax, std::fabs(v));
        int chosen = -1;
        double best = INFINITY;
        for (int k = 0; k <= 16; ++k) {
            const float c = amax * (0.5f + 0.03125f * (float) k);
            const double e = grid_error(x, c);
            if (chosen < 0 && P::fp32_to_fp16_rne(c) == d16) chosen = k;
            best = std::min(best, e);
        }
        if (chosen < 0) { ++candidate_bad; continue; }
        const double e_chosen = grid_error(x, amax * (0.5f + 0.03125f * (float) chosen));
        if (e_chosen > best * (1 + 1e-5) + 1e-20) ++optimal_bad;
        const double e_ggml = grid_error(x, amax);   // ggml's reference: d = amax
        if (e_chosen > e_ggml * (1 + 1e-5) + 1e-20) ++ggml_worse;
        if (e_chosen < e_ggml * 0.99) ++better_than_ggml;
    }
    check(nearest_bad == 0, std::to_string(blocks) + " blocks: every code the nearest level of the stored scale (" +
                                std::to_string(nearest_bad) + " not)");
    check(candidate_bad == 0, "the stored scale is one of the 17 candidates, rounded to fp16 (" + std::to_string(candidate_bad) + " not)");
    check(optimal_bad == 0, "no candidate fits better, each tried at all four levels (" + std::to_string(optimal_bad) + " did)");
    check(ggml_worse == 0 && better_than_ggml > blocks / 2,
          "never worse than ggml's d = amax, and better by 1% or more in " + std::to_string(better_than_ggml) + " of " +
              std::to_string(blocks));
    check(plus2 > 0, "the +2 level is used (" + std::to_string(plus2) + " codes), which ggml's reference never does");
}

void test_q8_0() {
    std::printf("Q8_0: ggml's quantize_row_q8_0_ref\n");
    {
        float x[32] = {127.0f, 2.5f, -2.5f, 0.5f, -0.5f, 1.5f, -126.6f, 0.49999997f};
        uint8_t b[34];
        const bool ok = M::q8_0_row(x, 32, b);
        const int8_t want[8] = {127, 3, -3, 1, -1, 2, -127, 0};
        bool q = ok && b[0] == 0x00 && b[1] == 0x3c;   // d = 127 / 127 = fp16 1.0
        for (int i = 0; i < 8; ++i) q = q && (int8_t) b[2 + i] == want[i];
        for (int i = 8; i < 32; ++i) q = q && b[2 + i] == 0;
        check(q, "amax 127: d = 1; 2.5 -> 3, -2.5 -> -3, 0.5 -> 1, 1.5 -> 2 (half away from zero), 0.49999997 -> 0");
    }
    int bad = 0;
    for (int n = 0; n < 2000; ++n) {
        float x[64];
        for (float& v : x) v = gauss() * (n % 3 == 0 ? 3.0f : 0.01f);
        uint8_t b[68];
        if (!M::q8_0_row(x, 64, b)) { ++bad; continue; }
        for (int blk = 0; blk < 2; ++blk) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[32 * blk + i]));
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            const uint16_t d16 = P::fp32_to_fp16_rne(d);
            if (b[34 * blk] != (d16 & 0xff) || b[34 * blk + 1] != (d16 >> 8)) ++bad;
            for (int i = 0; i < 32; ++i)
                if ((int8_t) b[34 * blk + 2 + i] != (int8_t) std::lround(x[32 * blk + i] * id)) ++bad;
        }
    }
    check(bad == 0, "2000 rows of 64: scale and codes as written out from ggml's reference (" + std::to_string(bad) + " differ)");
    float y[32] = {};
    y[3] = NAN;
    uint8_t b[34];
    check(!M::q8_0_row(y, 32, b), "a NaN: refused");
}

void test_to_f32() {
    std::printf("reading a tensor's values\n");
    const uint8_t f16[4] = {0x00, 0x3c, 0x00, 0xc0}, bf16[4] = {0x80, 0x3f, 0x00, 0xc0};
    float o[2];
    check(M::to_f32(f16, 1, 2, o) && o[0] == 1.0f && o[1] == -2.0f, "F16 0x3c00, 0xc000 -> 1, -2");
    check(M::to_f32(bf16, 30, 2, o) && o[0] == 1.0f && o[1] == -2.0f, "BF16 0x3f80, 0xc000 -> 1, -2");
    const float f[2] = {0.25f, -7.0f};
    check(M::to_f32((const uint8_t*) f, 0, 2, o) && o[0] == 0.25f && o[1] == -7.0f, "F32 as it is");
    std::vector<uint8_t> blk(200, 0);
    std::vector<float> w(256);
    check(!M::to_f32(blk.data(), 16, 256, w.data()), "IQ2_XXS (not read here): refused");
    check(!M::to_f32(blk.data(), 8, 33, w.data()), "a count that is not whole Q8_0 blocks: refused");
}

// ---- 2. one expert's blob ------------------------------------------------------------------------------------
void test_blob() {
    std::printf("an expert's blob (h 128, ff 64)\n");
    const int h = 128, ff = 64;
    std::vector<float> g((size_t) ff * h), u((size_t) ff * h), d((size_t) h * ff);
    for (auto& v : g) v = gauss() * 0.02f;
    for (auto& v : u) v = gauss() * 0.03f;
    for (auto& v : d) v = gauss() * 0.01f;
    std::vector<uint8_t> blob(M::expert_bytes(h, ff), 0xee);
    check(M::expert_blob(g.data(), u.data(), d.data(), h, ff, blob.data()), "made");
    check(blob.size() == 3ull * h * ff * 18 / 64, "expert_bytes = 3 x h x ff x 18 / 64 (" + std::to_string(blob.size()) + ")");
    // offsets written out from include/strata/kernels/cpu/expert.hpp: ROW_GU = h*2/8, ROW_D = ff*2/8, SC_GU = h/64,
    // SC_D = ff/64, O_D_CODES = 2*ff*ROW_GU, O_GU_SCALES = O_D_CODES + h*ROW_D, O_D_SCALES = O_GU_SCALES + 2*ff*SC_GU*2
    const size_t ROW_GU = h * 2 / 8, ROW_D = ff * 2 / 8, SC_GU = h / 64, SC_D = ff / 64;
    const size_t O_D_CODES = 2 * ff * ROW_GU, O_GU_SCALES = O_D_CODES + h * ROW_D, O_D_SCALES = O_GU_SCALES + 2 * ff * SC_GU * 2;
    int bad = 0;
    uint8_t q[18];
    for (int r = 0; r < ff; ++r)
        for (size_t b = 0; b < SC_GU; ++b)
            for (int which = 0; which < 2; ++which) {   // gate row r is blob row 2r, up row r is 2r + 1
                M::q2_0_block((which ? u : g).data() + (size_t) r * h + 64 * b, q);
                const size_t row = 2 * (size_t) r + (size_t) which;
                if (std::memcmp(&blob[row * ROW_GU + 16 * b], q + 2, 16) != 0) ++bad;
                if (std::memcmp(&blob[O_GU_SCALES + (row * SC_GU + b) * 2], q, 2) != 0) ++bad;
            }
    for (int r = 0; r < h; ++r)
        for (size_t b = 0; b < SC_D; ++b) {
            M::q2_0_block(d.data() + (size_t) r * ff + 64 * b, q);
            if (std::memcmp(&blob[O_D_CODES + r * ROW_D + 16 * b], q + 2, 16) != 0) ++bad;
            if (std::memcmp(&blob[O_D_SCALES + (r * SC_D + b) * 2], q, 2) != 0) ++bad;
        }
    check(bad == 0, "gate row r at row 2r, up at 2r + 1, then down; codes and scales in their planes (" + std::to_string(bad) + " misplaced)");
    std::vector<float> bg(g.size()), bu(u.size()), bd(d.size());
    M::blob_values(blob.data(), h, ff, bg.data(), bu.data(), bd.data());
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < g.size(); ++i) {
        e2 += std::pow(bg[i] - g[i], 2) + std::pow(bu[i] - u[i], 2) + std::pow(bd[i] - d[i], 2);
        r2 += std::pow(g[i], 2) + std::pow(u[i], 2) + std::pow(d[i], 2);
    }
    const double rel = std::sqrt(e2 / r2);
    char line[96];
    std::snprintf(line, sizeof line, "read back: relative RMS error %.3f (2-bit codes, gaussian weights)", rel);
    check(rel > 0.05 && rel < 0.6, line);
}

// ---- 3. make_rt on a draft layer in miniature ---------------------------------------------------------------
constexpr uint32_t F32 = 0, Q5_0 = 6, Q8_0 = 8, Q4_K = 12, Q6_K = 14;

/// Random blocks of `type` whose fp16 scales are small and finite (fixture payloads are a byte pattern, whose
/// "scales" can be NaN), F32 as gaussian values.
std::vector<uint8_t> valid_payload(uint32_t type, uint64_t elements) {
    int be = 0, bb = 0;
    strata::block_geometry(type, be, bb);
    std::vector<uint8_t> p((size_t) (elements / (uint64_t) be * (uint64_t) bb));
    if (type == F32) {
        for (uint64_t i = 0; i < elements; ++i) {
            const float v = gauss() * 0.1f;
            std::memcpy(&p[(size_t) i * 4], &v, 4);
        }
        return p;
    }
    for (auto& b : p) b = (uint8_t) rnd();
    const auto scale = [&](size_t at, float v) {
        const uint16_t h = P::fp32_to_fp16_rne(v);
        std::memcpy(&p[at], &h, 2);
    };
    for (size_t b = 0; b < p.size() / (size_t) bb; ++b) {
        const size_t o = b * (size_t) bb;
        if (type == Q8_0) scale(o, 0.0005f + 0.001f * uni());
        if (type == Q5_0) scale(o, 0.001f + 0.002f * uni());
        if (type == Q4_K) { scale(o, 0.0002f + 0.0004f * uni()); scale(o + 2, 0.0001f + 0.0002f * uni()); }
        if (type == Q6_K) scale(o + 208, 0.0002f + 0.0003f * uni());
    }
    return p;
}

struct Spec {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type;
};

/// The layer as blk.1 of a 2-block qwen4exp: n_embd 256, 4 streams (1024), low rank 32, experts 256 x 64 x 2.
std::vector<Spec> layer_specs() {
    const std::string b = "blk.1.";
    return {
        {b + "ffn_gate_exps.weight", {256, 64, 2}, Q4_K},  {b + "ffn_up_exps.weight", {256, 64, 2}, Q4_K},
        {b + "ffn_down_exps.weight", {64, 256, 2}, Q8_0},  {b + "nextn.eh_proj.weight", {512, 256}, Q4_K},
        {b + "attn_q.weight", {256, 512}, Q4_K},           {b + "attn_k.weight", {256, 128}, Q4_K},
        {b + "attn_v.weight", {256, 128}, Q6_K},           {b + "attn_output.weight", {512, 256}, Q4_K},
        {b + "attn_q_norm.weight", {48}, F32},             {b + "attn_k_norm.weight", {64}, F32},   // 192 B: padding follows
        {b + "ffn_gate_shexp.weight", {256, 64}, Q4_K},    {b + "ffn_up_shexp.weight", {256, 64}, Q4_K},
        {b + "ffn_down_shexp.weight", {64, 256}, Q8_0},    {b + "ffn_gate_inp.weight", {256, 2}, F32},
        {b + "ffn_gate_inp_shexp.weight", {256}, F32},     {b + "hc_attn_norm.weight", {1024}, F32},
        {b + "hc_attn_down.weight", {1024, 32}, Q4_K},     {b + "hc_attn_up.weight", {32, 1024}, Q5_0},
        {b + "hc_attn_inject.weight", {1024, 4}, Q4_K},    {b + "hc_ffn_norm.weight", {1024}, F32},
        {b + "hc_ffn_down.weight", {1024, 32}, Q6_K},      {b + "hc_ffn_up.weight", {32, 1024}, Q5_0},
        {b + "hc_ffn_inject.weight", {1024, 4}, Q4_K},     {b + "nextn.hc_head_norm.weight", {256, 4}, F32},
        {b + "nextn.hc_head_down.weight", {1024, 32}, Q4_K}, {b + "nextn.hc_head_up.weight", {32, 1024}, Q5_0},
        {b + "nextn.enorm.weight", {256}, F32},            {b + "nextn.hnorm.weight", {1024}, F32},
        {b + "indexer.k_norm.weight", {64}, F32},          {"token_embd.weight", {256, 16}, Q4_K},
    };
}

struct Model {
    fs::path path;
    std::map<std::string, std::vector<uint8_t>> payload;
    std::map<std::string, uint32_t> type;
};

/// Writes the model with valid payloads; `drop` leaves one tensor out, `arch` replaces the architecture.
Model write_layer(const fs::path& dir, const std::string& arch = "qwen4exp", const std::string& drop = "") {
    Model m;
    m.path = dir / "mtp.gguf";
    std::vector<fixture::Tensor> ts;
    std::vector<Spec> specs;
    for (const auto& s : layer_specs())
        if (s.name != drop) {
            specs.push_back(s);
            fixture::Tensor t;
            t.name = s.name;
            t.shape = s.shape;
            t.type = s.type;
            t.seed = (uint8_t) ts.size();
            ts.push_back(t);
        }
    const fixture::Written w = fixture::write(
        m.path, {fixture::str("general.architecture", arch), fixture::u32(arch + ".block_count", 2),
                 fixture::u32(arch + ".nextn_predict_layers", 1)},
        ts);
    std::fstream f(m.path, std::ios::binary | std::ios::in | std::ios::out);
    for (size_t i = 0; i < specs.size(); ++i) {
        uint64_t n = 1;
        for (uint64_t d : specs[i].shape) n *= d;
        auto p = valid_payload(specs[i].type, n);
        f.seekp((std::streamoff) (w.data_start + w.offsets[i]));
        f.write((const char*) p.data(), (std::streamsize) p.size());
        m.payload[specs[i].name] = std::move(p);
        m.type[specs[i].name] = specs[i].type;
    }
    return m;
}

std::vector<float> values(const Model& m, const std::string& name) {
    const auto& p = m.payload.at(name);
    int be = 0, bb = 0;
    strata::block_geometry(m.type.at(name), be, bb);
    std::vector<float> v(p.size() / (size_t) bb * (size_t) be);
    M::to_f32(p.data(), m.type.at(name), v.size(), v.data());
    return v;
}

struct Line {
    std::string kind;
    int64_t rows = 0, cols = 0;
    uint64_t off = 0, bytes = 0;
};
/// dense.txt as src/core/mtp.cpp reads it: name kind rows cols off bytes, one a line.
std::map<std::string, Line> parse_index(const fs::path& p, int& lines, bool& malformed) {
    std::map<std::string, Line> r;
    std::ifstream idx(p);
    std::string line;
    lines = 0;
    malformed = false;
    while (std::getline(idx, line)) {
        if (line.empty()) continue;
        std::istringstream is(line);
        std::string name;
        Line t;
        is >> name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) malformed = true;
        r[name] = t;
        ++lines;
    }
    return r;
}

/// A Q8_0 tensor of dense.bin against its source: every value within half a step of the block's scale d = amax/127,
/// plus what storing d as fp16 moves the 127th step (ggml rounds the codes with the unrounded d): d/2 + 127 |d16 - d|.
/// (A block of tiny values has a subnormal fp16 scale, which keeps only a few bits.)
bool q8_close(const std::string& bin, const Line& t, const std::vector<float>& src, int64_t src_cols, int64_t col0) {
    const uint8_t* p = (const uint8_t*) bin.data() + t.off;
    float out[32];
    for (int64_t r = 0; r < t.rows; ++r)
        for (int64_t b = 0; b < t.cols / 32; ++b) {
            const uint8_t* blk = p + (uint64_t) (r * (t.cols / 32) + b) * 34;
            strata::dequantize_q8_0(blk, out);
            const float* x = &src[(size_t) (r * src_cols + col0 + b * 32)];
            double amax = 0;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, (double) std::fabs(x[j]));
            const double d = amax / 127.0, d16 = strata::fp16_to_fp32(strata::read_u16(blk));
            const double bound = d * 0.5 * (1 + 1e-6) + 127.0 * std::fabs(d16 - d) + 1e-30;
            for (int j = 0; j < 32; ++j)
                if (std::fabs((double) out[j] - (double) x[j]) > bound) return false;
        }
    return true;
}

void test_make_rt() {
    std::printf("make_rt on a draft layer in miniature\n");
    TempDir t;
    const Model m = write_layer(t.path);
    const fs::path vocab = t.path / "vocab.bin";
    {
        const int32_t ids[3] = {5, 0, 248000};
        std::ofstream f(vocab, std::ios::binary);
        f.write((const char*) ids, sizeof ids);
    }
    M::Options o;
    o.gguf = m.path.string();
    o.out = (t.path / "rt").string();
    o.draft_vocab = vocab.string();
    o.h = 256;
    o.ff = 64;
    o.ne = 2;
    o.threads = 2;
    std::string log, err;
    const bool ok = M::make_rt(o, log, err);
    check(ok, "made" + (ok ? std::string() : ": " + err));
    if (!ok) return;
    const fs::path rt = o.out;
    bool files = true;
    for (const auto& n : M::outputs()) files = files && fs::exists(rt / n) && !fs::exists(rt / (n + ".tmp"));
    check(files, "dense.txt, dense.bin, experts.bin, draft_vocab.bin, strata-mtp.json; no .tmp left");

    int lines = 0;
    bool malformed = false;
    const auto idx = parse_index(rt / "dense.txt", lines, malformed);
    std::set<std::string> want = {"fc_embedding.weight", "fc_hidden.weight"};
    for (const auto& e : M::entries()) want.insert(e.engine);
    std::set<std::string> got;
    for (const auto& kv : idx) got.insert(kv.first);
    check(lines == 26 && !malformed && got == want, "26 lines, each parsed as the engine parses it, the 26 names the engine reads");
    const char* required[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                              "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    bool q8 = true;
    for (const char* n : required) q8 = q8 && idx.count(n) && idx.at(n).kind == "q8_0";
    check(q8, "the nine the engine requires as q8_0 are q8_0 (src/core/mtp.cpp's `required`)");

    const std::string bin = read_all(rt / "dense.bin");
    bool aligned = true, sized = true;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (const auto& kv : idx) {
        const Line& l = kv.second;
        aligned = aligned && l.off % 256 == 0;
        const uint64_t n = (uint64_t) (l.rows * l.cols);
        const uint64_t want_bytes = l.kind == "q8_0" ? n / 32 * 34 : l.kind == "bf16" ? n * 2 : n * 4;
        sized = sized && l.bytes == want_bytes && l.off + l.bytes <= bin.size() && (l.kind != "f32" || l.rows == 1);
        spans.push_back({l.off, l.off + l.bytes});
    }
    std::sort(spans.begin(), spans.end());
    bool apart = true;
    for (size_t i = 1; i < spans.size(); ++i) apart = apart && spans[i].first >= spans[i - 1].second;
    check(aligned && sized && apart, "every offset a multiple of 256, bytes = rows x cols in its kind, inside dense.bin, none overlapping");
    const auto shape = [&](const char* n, int64_t r, int64_t c) { return idx.at(n).rows == r && idx.at(n).cols == c; };
    check(shape("self_attn.q_proj.weight", 512, 256) && shape("self_attn.o_proj.weight", 256, 512) &&
              shape("mlp.gate.weight", 2, 256) && shape("mlp.shared_expert_gate.weight", 1, 256) &&
              shape("attn_hyper_connection.input_mix_weight_down.weight", 32, 1024) &&
              shape("attn_hyper_connection.block_inject_weight.weight", 4, 1024) &&
              shape("hyper_connection_mixer.hc_norm.weight", 1, 1024) && shape("pre_fc_norm_hidden.weight", 1, 1024) &&
              shape("fc_embedding.weight", 256, 256) && shape("fc_hidden.weight", 256, 256),
          "rows = the outputs, cols = the inputs (the checkpoint's [out, in]); the f32 norms one row; the shared gate 1 x 256");
    check(idx.at("mlp.gate.weight").kind == "bf16" && idx.at("mlp.shared_expert_gate.weight").kind == "bf16" &&
              idx.at("hyper_connection_mixer.input_mix_weight_up.weight").kind == "bf16" &&
              idx.at("self_attn.q_norm.weight").kind == "f32",
          "the routers and hyper-connections bf16 (an F32 router included), the norms f32");

    // values against their sources
    const auto f32_at = [&](const char* n) {
        const Line& l = idx.at(n);
        std::vector<float> v((size_t) l.cols);
        std::memcpy(v.data(), bin.data() + l.off, (size_t) l.bytes);
        return v;
    };
    const auto enorm = values(m, "blk.1.nextn.enorm.weight"), hnorm = values(m, "blk.1.nextn.hnorm.weight"),
               hcn = values(m, "blk.1.hc_attn_norm.weight");
    const auto e_out = f32_at("pre_fc_norm_embedding.weight"), h_out = f32_at("pre_fc_norm_hidden.weight"),
               hc_out = f32_at("attn_hyper_connection.hc_norm.weight");
    check(e_out == enorm && h_out == hnorm && hc_out == hcn,
          "by default every norm as stored, the pre-fc norms too (llama.cpp's converter already added the 1)");
    {
        const Line& l = idx.at("mlp.gate.weight");
        const auto src = values(m, "blk.1.ffn_gate_inp.weight");
        bool close = src.size() == (size_t) (l.rows * l.cols);
        for (size_t i = 0; close && i < src.size(); ++i) {
            const float y = strata::bf16_to_fp32(strata::read_u16((const uint8_t*) bin.data() + l.off + 2 * i));
            close = std::fabs(y - src[i]) <= std::fabs(src[i]) * (1.0f / 256.0f);
        }
        check(close, "mlp.gate (F32 in the GGUF): bf16 within half a step of each value");
    }
    const auto eh = values(m, "blk.1.nextn.eh_proj.weight");
    check(q8_close(bin, idx.at("fc_embedding.weight"), eh, 512, 0) && q8_close(bin, idx.at("fc_hidden.weight"), eh, 512, 256),
          "fc_embedding = eh_proj's first 256 inputs, fc_hidden the second 256 (each value within half a Q8_0 step)");
    check(q8_close(bin, idx.at("self_attn.v_proj.weight"), values(m, "blk.1.attn_v.weight"), 256, 0) &&
              q8_close(bin, idx.at("self_attn.q_proj.weight"), values(m, "blk.1.attn_q.weight"), 256, 0) &&
              q8_close(bin, idx.at("mlp.shared_expert.down_proj.weight"), values(m, "blk.1.ffn_down_shexp.weight"), 64, 0),
          "q_proj (Q4_K), v_proj (Q6_K), the shared down (Q8_0): within half a Q8_0 step");

    // experts.bin: expert e at e x blob, each the blob of its source rows
    const std::string ex = read_all(rt / "experts.bin");
    const uint64_t blob = M::expert_bytes(256, 64);
    bool placed = ex.size() == 2 * blob;
    const auto g = values(m, "blk.1.ffn_gate_exps.weight"), u = values(m, "blk.1.ffn_up_exps.weight"),
               d = values(m, "blk.1.ffn_down_exps.weight");
    for (int e = 0; placed && e < 2; ++e) {
        std::vector<uint8_t> b((size_t) blob);
        M::expert_blob(g.data() + (size_t) e * 256 * 64, u.data() + (size_t) e * 256 * 64, d.data() + (size_t) e * 256 * 64,
                       256, 64, b.data());
        placed = std::memcmp(ex.data() + (size_t) (e * blob), b.data(), (size_t) blob) == 0;
    }
    check(placed, "experts.bin: 2 x " + std::to_string(blob) + " B, expert e at e x blob, made from its own rows");
    check(read_all(rt / "draft_vocab.bin") == read_all(vocab), "draft_vocab.bin: the given file, byte for byte");
    const std::string stamp = read_all(rt / "strata-mtp.json");
    check(stamp.find("\"embedding-first\"") != std::string::npos && stamp.find("\"prefc_plus_one\": false") != std::string::npos &&
              stamp.find("\"layer\": 1") != std::string::npos,
          "strata-mtp.json records the layer and both choices");

    // the other way round, the norms as stored, and one thread: dense.bin moves only where the choices say
    {
        M::Options o2 = o;
        o2.out = (t.path / "rt2").string();
        o2.hidden_first = true;
        o2.prefc_plus_one = true;
        o2.threads = 1;
        o2.draft_vocab.clear();
        std::string l2, e2;
        const bool ok2 = M::make_rt(o2, l2, e2);
        check(ok2 && !fs::exists(fs::path(o2.out) / "draft_vocab.bin"), "--fc-order hidden-first --prefc-plus-one on, one thread: made, no draft_vocab.bin");
        if (ok2) {
            int n2 = 0;
            bool mal2 = false;
            const auto idx2 = parse_index(fs::path(o2.out) / "dense.txt", n2, mal2);
            const std::string bin2 = read_all(fs::path(o2.out) / "dense.bin");
            check(q8_close(bin2, idx2.at("fc_hidden.weight"), eh, 512, 0) && q8_close(bin2, idx2.at("fc_embedding.weight"), eh, 512, 256),
                  "hidden-first: fc_hidden = the first 256 inputs, fc_embedding the second");
            const auto f32_2 = [&](const char* n) {
                std::vector<float> v((size_t) idx2.at(n).cols);
                std::memcpy(v.data(), bin2.data() + idx2.at(n).off, v.size() * 4);
                return v;
            };
            const auto e2v = f32_2("pre_fc_norm_embedding.weight"), h2v = f32_2("pre_fc_norm_hidden.weight");
            bool plus = e2v.size() == enorm.size() && h2v.size() == hnorm.size();
            for (size_t i = 0; plus && i < enorm.size(); ++i) plus = e2v[i] == enorm[i] + 1.0f;
            for (size_t i = 0; plus && i < hnorm.size(); ++i) plus = h2v[i] == hnorm[i] + 1.0f;
            check(plus && f32_2("attn_hyper_connection.hc_norm.weight") == hcn,
                  "--prefc-plus-one on: the two pre-fc norms as 1 + w, a hyper-connection norm still as stored");
            check(read_all(fs::path(o2.out) / "experts.bin") == ex, "experts.bin the same bytes from one thread as from two");
            bool same_rest = true;
            for (const auto& kv : idx) {
                if (kv.first == "fc_embedding.weight" || kv.first == "fc_hidden.weight" || kv.first.rfind("pre_fc_norm", 0) == 0) continue;
                const Line& a = kv.second;
                const Line& b2 = idx2.at(kv.first);
                same_rest = same_rest && a.off == b2.off && bin.compare(a.off, a.bytes, bin2, b2.off, b2.bytes) == 0;
            }
            check(same_rest, "every other tensor the same bytes at the same offset");
        }
    }

    // refusals: nothing written
    const auto nothing = [](const fs::path& dir) {
        for (const auto& n : M::outputs())
            if (fs::exists(dir / n) || fs::exists(dir / (n + ".tmp"))) return false;
        return true;
    };
    {
        std::string l, e;
        M::Options r = o;   // the first directory again: dense.txt is there
        const std::string before = read_all(rt / "dense.txt");
        check(!M::make_rt(r, l, e) && e.find("already there") != std::string::npos && read_all(rt / "dense.txt") == before,
              "--out holding dense.txt: refused, the file untouched");
    }
    {
        TempDir t2;
        const Model m2 = write_layer(t2.path, "qwen35moe");
        M::Options r = o;
        r.gguf = m2.path.string();
        r.out = (t2.path / "rt").string();
        std::string l, e;
        check(!M::make_rt(r, l, e) && e.find("qwen4exp") != std::string::npos && nothing(r.out), "another architecture: refused, nothing written");
    }
    {
        TempDir t3;
        const Model m3 = write_layer(t3.path, "qwen4exp", "blk.1.hc_ffn_up.weight");
        M::Options r = o;
        r.gguf = m3.path.string();
        r.out = (t3.path / "rt").string();
        std::string l, e;
        check(!M::make_rt(r, l, e) && e.find("blk.1.hc_ffn_up.weight") != std::string::npos && nothing(r.out),
              "a tensor missing: refused, named, nothing written");
    }
    // a NaN on each path to dense.bin: an f32 norm (hnorm, the last tensor written, when experts.bin and dense.bin are
    // .tmp files), a bf16 router from F32, and a Q8_0 projection from a Q4_K block whose scale is NaN (eh_proj)
    const struct { const char* tensor; uint64_t at; uint16_t bits; const char* what; } nans[] = {
        {"blk.1.nextn.hnorm.weight", 4 * 17 + 2, 0x7fc0, "an f32 norm (the last tensor)"},
        {"blk.1.ffn_gate_inp.weight", 4 * 3 + 2, 0x7fc0, "a bf16 router (F32 in the GGUF)"},
        {"blk.1.nextn.eh_proj.weight", 144 * 2, 0x7e00, "a q8_0 projection (a Q4_K scale)"},
    };
    for (const auto& n : nans) {
        TempDir t4;
        const Model m4 = write_layer(t4.path);
        uint64_t at = 0;
        {
            const strata::GgufModel g4 = strata::GgufModel::open(m4.path.string());
            size_t s = 0;
            const strata::TensorInfo* ti = g4.find(n.tensor, &s);
            at = g4.shard(s).data_start() + ti->offset + n.at;   // F32: the high half of a value; Q4_K: a block's d
        }
        {
            std::fstream f(m4.path, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp((std::streamoff) at);
            f.write((const char*) &n.bits, 2);
        }
        M::Options r = o;
        r.gguf = m4.path.string();
        r.out = (t4.path / "rt").string();
        std::string l, e;
        check(!M::make_rt(r, l, e) && e.find("not finite") != std::string::npos && e.find(n.tensor) != std::string::npos &&
                  nothing(r.out),
              std::string("a NaN in ") + n.what + ": refused, named, every .tmp removed");
    }
    {
        M::Options r = o;
        r.out = (t.path / "rt-geom").string();
        r.ff = 128;
        std::string l, e;
        check(!M::make_rt(r, l, e) && e.find("geometry") != std::string::npos && nothing(r.out), "experts of another geometry: refused");
    }
    {
        const fs::path bad = t.path / "bad-vocab.bin";
        std::ofstream(bad, std::ios::binary) << "12345";
        M::Options r = o;
        r.out = (t.path / "rt-vocab").string();
        r.draft_vocab = bad.string();
        std::string l, e;
        check(!M::make_rt(r, l, e) && e.find("int32") != std::string::npos && nothing(r.out), "a draft vocabulary of 5 bytes: refused");
    }
}

#if defined(STRATA_MTP_TEST_LAYOUT)
// ---- 4. against the engine and ggml --------------------------------------------------------------------------
static_assert(M::kH == strata::kernels::cpu::H && M::kFF == strata::kernels::cpu::FF && M::kNE == strata::kernels::cpu::NE,
              "the tool's geometry is the CPU expert kernel's");
static_assert(3ull * M::kH * M::kFF * 18 / 64 == strata::kernels::cpu::BLOB, "expert_bytes is the kernel's BLOB");

bool kernel_check();
int run_isolated(bool (*f)());

void test_engine_layout() {
    std::printf("against the engine's expert kernel and ggml\n");
    namespace C = strata::kernels::cpu;
    const M::BlobLayout L(M::kH, M::kFF);
    check(M::expert_bytes(M::kH, M::kFF) == C::BLOB && L.d_codes == C::O_D_CODES && L.gu_scales == C::O_GU_SCALES &&
              L.d_scales == C::O_D_SCALES,
          "expert_bytes and the four plane offsets equal expert.hpp's BLOB and O_*");

    // every dequantizer the tool reads with, bit for bit with ggml's to_float
    struct T { uint32_t type; std::vector<size_t> scales; };
    const std::vector<T> types = {{2, {0}}, {6, {0}}, {7, {0, 2}}, {8, {0}}, {11, {108}}, {12, {0, 2}}, {13, {0, 2}},
                                  {14, {208}}, {20, {0}}, {23, {0}}, {42, {0}}};
    for (const auto& t : types) {
        const auto* tr = ggml_get_type_traits((ggml_type) t.type);
        int be = 0, bb = 0;
        strata::block_geometry(t.type, be, bb);
        if (tr == nullptr || tr->to_float == nullptr || tr->blck_size != be || tr->type_size != (size_t) bb) {
            check(false, std::string("type ") + std::to_string(t.type) + ": ggml's geometry differs or it has no to_float");
            continue;
        }
        const size_t nb = 512;
        std::vector<uint8_t> raw(nb * (size_t) bb);
        for (auto& b : raw) b = (uint8_t) rnd();
        for (size_t b = 0; b < nb; ++b)
            for (size_t at : t.scales) {
                uint16_t h = (uint16_t) (rnd() & 0x7bffu);   // any finite half, either sign
                if (rnd() & 1) h |= 0x8000u;
                std::memcpy(&raw[b * (size_t) bb + at], &h, 2);
            }
        std::vector<float> mine(nb * (size_t) be), want(mine.size());
        const bool ok = M::to_f32(raw.data(), t.type, mine.size(), mine.data());
        tr->to_float(raw.data(), want.data(), (int64_t) want.size());
        check(ok && std::memcmp(mine.data(), want.data(), mine.size() * 4) == 0,
              std::string(tr->type_name) + ": " + std::to_string(mine.size()) + " values, bit for bit with ggml's to_float");
    }

    // one expert of the real geometry through the engine's own scalar kernel, in a child process: expert.cpp is
    // compiled with AVX-512 flags (its VNNI kernel sits beside the scalar one), and whether the compiler used them in
    // the scalar kernel depends on the compiler (gcc 13 did not, ROCm's clang did), so on a CPU without AVX-512 (the
    // Steam Deck's Zen 2) it may stop on an illegal instruction.  That is reported as not run, never as a pass.
    switch (run_isolated(kernel_check)) {
    case 0: break;
    case 1: check(false, "s2_expert_scalar on the blob (above)"); break;
    default:
        std::printf("  %-100s %s\n", "s2_expert_scalar on the blob: NOT RUN (an illegal instruction: expert.cpp is built for AVX-512)",
                    "skipped");
    }
}

/// The kernel check of test_engine_layout: true when it passed.
bool kernel_check() {
    namespace C = strata::kernels::cpu;
    const int failed_before = g_fail;
    const int H = M::kH, FF = M::kFF;
    std::vector<float> g((size_t) FF * H), u(g.size()), d((size_t) H * FF), x((size_t) H);
    for (auto& v : g) v = gauss() * 0.02f;
    for (auto& v : u) v = gauss() * 0.02f;
    for (auto& v : d) v = gauss() * 0.02f;
    for (auto& v : x) v = gauss();
    std::vector<uint8_t> blob(C::BLOB);
    check(M::expert_blob(g.data(), u.data(), d.data(), H, FF, blob.data()), "an expert of 2560 x 640 made");
    std::vector<float> out((size_t) H);
    C::s2_expert_scalar(blob.data(), x.data(), out.data(), false);
    // the reference: each row as a plain Q2_0 row (q2_0_block, dequantize_q2_0), in double, SwiGLU as the kernel
    const auto deq = [](const std::vector<float>& w) {
        std::vector<float> r(w.size());
        uint8_t q[18];
        for (size_t b = 0; b < w.size() / 64; ++b) {
            M::q2_0_block(w.data() + 64 * b, q);
            strata::dequantize_q2_0(q, r.data() + 64 * b);
        }
        return r;
    };
    const auto G = deq(g), U = deq(u), D = deq(d);
    const auto ref = [&](const std::vector<float>& gg, const std::vector<float>& uu) {
        std::vector<double> ff((size_t) FF), o((size_t) H);
        for (int r = 0; r < FF; ++r) {
            double sg = 0, su = 0;
            for (int j = 0; j < H; ++j) {
                sg += (double) gg[(size_t) r * H + j] * x[(size_t) j];
                su += (double) uu[(size_t) r * H + j] * x[(size_t) j];
            }
            ff[(size_t) r] = sg / (1 + std::exp(-sg)) * su;
        }
        for (int c = 0; c < H; ++c) {
            double a = 0;
            for (int r = 0; r < FF; ++r) a += (double) D[(size_t) c * FF + r] * ff[(size_t) r];
            o[(size_t) c] = a;
        }
        return o;
    };
    const auto rel = [&](const std::vector<double>& o) {
        double num = 0, den = 0;
        for (int c = 0; c < H; ++c) {
            num += std::fabs(out[(size_t) c] - o[(size_t) c]);
            den += std::fabs(o[(size_t) c]);
        }
        return num / den;
    };
    const double right = rel(ref(G, U)), swapped = rel(ref(U, G));
    char line[160];
    std::snprintf(line, sizeof line, "s2_expert_scalar on the blob vs the reference: rel %.2e (gate and up swapped: %.2e)",
                  right, swapped);
    check(right < 1e-4 && swapped > 0.1, line);
    return g_fail == failed_before;
}

/// Runs `f` in a child process where there is fork(): 0 passed, 1 failed, 2 stopped on an illegal instruction.
/// Elsewhere (Windows) `f` runs here when the CPU has AVX-512, and is reported not run when it has not.
int run_isolated(bool (*f)()) {
#if defined(_WIN32)
    if (!strata::kernels::cpu::cpu_avx512_ok()) return 2;
    return f() ? 0 : 1;
#else
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid < 0) return f() ? 0 : 1;
    if (pid == 0) {
        const bool ok = f();
        std::fflush(stdout);
        _exit(ok ? 0 : 1);
    }
    int st = 0;
    if (waitpid(pid, &st, 0) != pid) return 1;
    if (WIFSIGNALED(st) && WTERMSIG(st) == SIGILL) return 2;
    return WIFEXITED(st) && WEXITSTATUS(st) == 0 ? 0 : 1;
#endif
}
#endif
}  // namespace

int main() {
    const auto run = [](void (*t)(), const char* name) {
        try {
            t();
        } catch (const std::exception& e) {
            check(false, std::string(name) + " threw: " + e.what());
        }
    };
    run(test_q2_0, "Q2_0");
    run(test_q8_0, "Q8_0");
    run(test_to_f32, "to_f32");
    run(test_blob, "the blob");
#if defined(STRATA_MTP_TEST_LAYOUT)
    run(test_engine_layout, "the engine's layout");
#endif
    run(test_make_rt, "make_rt");
    if (g_fail) {
        std::printf("mtp_test: %d check(s) FAILED\n", g_fail);
        return 1;
    }
    std::printf("mtp_test: all checks passed\n");
    return 0;
}
