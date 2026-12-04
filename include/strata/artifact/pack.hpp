// include/strata/artifact/pack.hpp - the pack directory `strata` reads, made from a Qwen3.8-Flash-Next (qwen4exp)
// model's GGUF shards: index.txt, dense.bin, native_experts.txt and conversions.json (and compat-bf16.json with
// --compat-bf16).  The `strata-pack` program (src/artifact/pack_main.cpp) is its command line.
//
// A C++ port of upstream's tools/iq_pack.py (PolyStrata v0.1.45-poly.1, VecSzn and contributors; its FORM table
// from eddoursul/Strata), which Pro-Strata left out with the other Python tools (13 November 2026).  What it writes
// follows the engine's own readers, not the Python's output: WeightTable::load (src/core/weights.cpp, the 19
// fields of an index row) and expert_layout_load (src/kernels/cpu/expert_layout.cpp, native_experts.txt v3/v4).
//
// Ported: the standalone pack and --compat-bf16.  Not ported, and refused by name: --base (a Q2_0 pack's shared
// dense.bin), --experts-bin (a copy of the experts; the engine reads them from the GGUF in place), NVFP4 experts
// (they need experts.bin for their scale tails), and dequantizing any quantized type but Q8_0 for --compat-bf16
// (the only one a file packed so far needed: Unsloth's hyper-connection projections and PLE value).  Not written:
// the tokenizer directory, which upstream's Python server read; unbiased-strata reads the vocabulary and the chat
// template from the GGUF (`-m`).
//
// Every tensor is written as the GGUF stores it, or converted as FORM says and recorded in conversions.json:
//   F32 -> BF16 whose values are exactly BF16 (low 16 bits zero)    exact, by default
//   F32 with other values, F16 or Q8_0 -> BF16                      rounds (nearest-even): only with --compat-bf16
//   F32 -> F16 (ple_conv1d)                                         index kind 3, narrowed by the engine's loader
//   F16 / BF16 -> F32                                               exact widening, by default
// Quantized tensors FORM does not name (experts, attention, shared experts, token_embd, output, the PLE key) are
// served by the engine from the GGUF (--native): their index rows carry the shape only.
#pragma once

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace strata::pack {

constexpr uint64_t kAlign = 64;
constexpr uint32_t kF32 = 0, kF16 = 1, kQ8_0 = 8, kBF16 = 30, kNVFP4 = 40;

inline bool is_float(uint32_t t) { return t == kF32 || t == kF16 || t == kBF16; }

// ---- SHA-256 (FIPS 180-4), for conversions.json's source_sha256 ------------------------------------------------
class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        static const uint32_t init[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        std::memcpy(h_, init, sizeof h_);
        len_ = 0;
        used_ = 0;
    }
    void update(const uint8_t* p, size_t n) {
        len_ += n;
        while (n > 0) {
            const size_t take = std::min(n, (size_t) 64 - used_);
            std::memcpy(buf_ + used_, p, take);
            used_ += take;
            p += take;
            n -= take;
            if (used_ == 64) {
                block(buf_);
                used_ = 0;
            }
        }
    }
    std::string hex() {
        const uint64_t bits = len_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (used_ != 56) update(&zero, 1);
        uint8_t be[8];
        for (int i = 0; i < 8; ++i) be[i] = (uint8_t) (bits >> (56 - 8 * i));
        update(be, 8);
        static const char* d = "0123456789abcdef";
        std::string s;
        for (uint32_t w : h_)
            for (int i = 28; i >= 0; i -= 4) s.push_back(d[(w >> i) & 15u]);
        reset();
        return s;
    }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* b) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t) b[4 * i] << 24 | (uint32_t) b[4 * i + 1] << 16 | (uint32_t) b[4 * i + 2] << 8 | b[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], bb = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = bb;
            bb = a;
            a = t1 + t2;
        }
        h_[0] += a;
        h_[1] += bb;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
    }
    uint32_t h_[8];
    uint64_t len_ = 0;
    uint8_t buf_[64];
    size_t used_ = 0;
};

inline std::string sha256_hex(const uint8_t* p, size_t n) {
    Sha256 s;
    s.update(p, n);
    return s.hex();
}

// ---- float conversions ------------------------------------------------------------------------------------------
inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

/// fp32 -> bf16, round to nearest even: ggml_compute_fp32_to_bf16 for finite values (the caller refuses the rest).
inline uint16_t fp32_to_bf16_rne(float f) {
    const uint32_t u = f32_bits(f);
    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

/// fp32 -> fp16, round to nearest even, overflow to infinity (numpy's astype(float16), which iq_pack.py used).
inline uint16_t fp32_to_fp16_rne(float f) {
    const uint32_t x = f32_bits(f);
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000u);
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t) (sign | (ax > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (ax >= 0x477ff000u) return (uint16_t) (sign | 0x7c00u);   // 65520 and up round to infinity
    const uint32_t e = ax >> 23;
    if (ax < 0x38800000u) {                                       // under 2^-14: a subnormal half, or zero
        if (e < 102) return sign;                                 // under 2^-25 rounds to zero
        const uint32_t m = (ax & 0x7fffffu) | 0x800000u;          // value = m * 2^(e-150); unit 2^-24
        const uint32_t s = 126 - e;                               // 14 .. 24
        uint32_t q = m >> s;
        const uint32_t rem = m & ((1u << s) - 1u), half = 1u << (s - 1);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (uint16_t) (sign | q);
    }
    uint32_t h = ((e - 112) << 10) | ((ax & 0x7fffffu) >> 13);
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}

/// The tensor's values as float32: float types exactly, quantized types through ggml's arithmetic (dequant.hpp).
/// False for a type this port does not dequantize.
inline bool values_f32(const uint8_t* raw, uint32_t type, uint64_t elements, std::vector<float>& out) {
    out.resize((size_t) elements);
    if (type == kF32) {
        std::memcpy(out.data(), raw, (size_t) elements * 4);
        return true;
    }
    if (type == kF16 || type == kBF16) {
        for (uint64_t i = 0; i < elements; ++i) {
            const uint16_t h = read_u16(raw + 2 * i);
            out[(size_t) i] = type == kF16 ? fp16_to_fp32(h) : bf16_to_fp32(h);
        }
        return true;
    }
    int be = 0, bb = 0;
    if (!block_geometry(type, be, bb) || elements % (uint64_t) be != 0) return false;
    void (*block)(const uint8_t*, float*) = nullptr;
    switch (type) {
    case 2: block = dequantize_q4_0; break;
    case 6: block = dequantize_q5_0; break;
    case 7: block = dequantize_q5_1; break;
    case 8: block = dequantize_q8_0; break;
    case 11: block = dequantize_q3_K; break;
    case 12: block = dequantize_q4_K; break;
    case 13: block = dequantize_q5_K; break;
    case 14: block = dequantize_q6_K; break;
    case 20: block = dequantize_iq4_nl; break;
    case 23: block = dequantize_iq4_xs; break;
    case 42: block = dequantize_q2_0; break;
    default: return false;
    }
    for (uint64_t b = 0; b < elements / (uint64_t) be; ++b)
        block(raw + b * (uint64_t) bb, out.data() + b * (uint64_t) be);
    return true;
}

// ---- what the engine reads, and in which form -------------------------------------------------------------------
/// The tensor name without its `blk.N.` prefix.
inline std::string role_of(const std::string& name) {
    if (name.compare(0, 4, "blk.") != 0) return name;
    size_t i = 4;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') ++i;
    if (i == 4 || i >= name.size() || name[i] != '.') return name;
    return name.substr(i + 1);
}

/// The float form the engine reads a pack tensor in ("BF16", "F16", "F32"), or nullptr (as stored / from the GGUF).
/// iq_pack.py's FORM table: the residual, router, GDN, QSA and PLE kernels read these small projections as BF16, the
/// norms as F32 and the PLE convolution as F16.
inline const char* form_of(const std::string& name) {
    static const std::map<std::string, const char*> form = {
        {"ffn_gate_inp.weight", "BF16"}, {"ffn_gate_inp_shexp.weight", "BF16"},
        {"hc_attn_down.weight", "BF16"}, {"hc_attn_up.weight", "BF16"}, {"hc_attn_inject.weight", "BF16"},
        {"hc_ffn_down.weight", "BF16"}, {"hc_ffn_up.weight", "BF16"}, {"hc_ffn_inject.weight", "BF16"},
        {"output_hc_down.weight", "BF16"}, {"output_hc_up.weight", "BF16"},
        {"indexer.k_proj.weight", "BF16"}, {"indexer.q_proj.weight", "BF16"},
        {"ssm_alpha.weight", "BF16"}, {"ssm_beta.weight", "BF16"},
        {"ple_key.weight", "BF16"}, {"ple_value.weight", "BF16"}, {"ple_conv1d.weight", "F16"},
        {"attn_q_norm.weight", "F32"}, {"attn_k_norm.weight", "F32"}, {"hc_attn_norm.weight", "F32"},
        {"hc_ffn_norm.weight", "F32"}, {"output_hc_norm.weight", "F32"}, {"indexer.q_norm.weight", "F32"},
        {"indexer.k_norm.weight", "F32"}, {"ple_norm_conv.weight", "F32"}, {"ple_norm_key.weight", "F32"},
        {"ple_norm_query.weight", "F32"}, {"ssm_a", "F32"}, {"ssm_conv1d.weight", "F32"}, {"ssm_dt.bias", "F32"},
        {"ssm_norm.weight", "F32"},
    };
    const auto it = form.find(role_of(name));
    return it == form.end() ? nullptr : it->second;
}

/// PLE key encodings the engine's native PLE key serves from the GGUF: Q2_0, Q8_0, Q4_K, Q6_K, IQ3_XXS, IQ4_XS
/// (src/core/native_dense.cpp).  Another quantized key takes the BF16 path (--compat-bf16).
inline bool native_ple_key(const std::string& name, uint32_t type) {
    return name == "blk.1.ple_key.weight" && (type == 42 || type == kQ8_0 || type == 12 || type == 14 || type == 18 || type == 23);
}
inline int64_t blk_index(const std::string& name) {
    if (name.compare(0, 4, "blk.") != 0) return -1;
    size_t i = 4;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') ++i;
    if (i == 4 || i >= name.size() || name[i] != '.') return -1;
    return std::atoll(name.c_str() + 4);
}
inline int64_t trunk_layer_count(const GgufModel& m) {
    const MetaValue* bc = m.meta().get("qwen4exp.block_count");
    if (bc && bc->is_num() && bc->u > 0) {
        int64_t n = (int64_t) bc->u;
        const MetaValue* nextn = m.meta().get("qwen4exp.nextn_predict_layers");
        if (nextn && nextn->is_num() && (int64_t) nextn->u > 0 && (int64_t) nextn->u < n)
            n -= (int64_t) nextn->u;
        return n;
    }
    return -1;
}
inline bool is_expert(const std::string& name) {
    return name.compare(0, 4, "blk.") == 0 && name.size() > 12 && name.compare(name.size() - 12, 12, "_exps.weight") == 0;
}
/// The 28.8 GB n-gram (PLE) table: read from its GGUF by the engine (--ple-gguf, or found by name).
inline bool not_in_pack(const std::string& name) { return name == "per_layer_token_embd.weight"; }

inline std::string lower(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

// ---- one tensor's pack form -------------------------------------------------------------------------------------
struct Record {                 // a conversion, for conversions.json
    std::string src_type, dst_type, method;
    bool exact = false;
    double max_abs_err = 0;
};
struct Converted {
    std::string error;          // non-empty: refused
    int kind = 0;               // index kind: 2 F32, 3 F32 the loader narrows to F16, 4 BF16, 5 F16
    std::vector<uint8_t> data;  // the bytes dense.bin stores
    uint64_t dst_bytes = 0;     // the bytes the engine's arena takes
    bool converted = false;
    Record rec;
};

/// iq_pack.py's convert(): the pack form of a tensor the engine reads from dense.bin.
inline Converted convert(const std::string& name, uint32_t type, const uint8_t* raw, uint64_t nbytes, uint64_t elements,
                         bool compat_bf16) {
    Converted c;
    const std::string tname = ggml_type_name(type);
    const char* form = form_of(name);
    auto as_stored = [&]() {
        c.kind = type == kBF16 ? 4 : type == kF16 ? 5 : 2;
        c.data.assign(raw, raw + nbytes);
        c.dst_bytes = nbytes;
    };
    if (form == nullptr || tname == form) {
        if (!is_float(type)) {
            c.error = name + " is " + tname + ": a quantized tensor the engine reads from the pack, which it cannot be";
            return c;
        }
        as_stored();
        return c;
    }
    std::vector<float> v;
    if (!values_f32(raw, type, elements, v)) {
        c.error = name + " is " + tname + ", but the engine reads " + form + " and this port does not dequantize " + tname;
        return c;
    }
    c.converted = true;
    c.rec.src_type = tname;
    c.rec.dst_type = form;
    auto all_finite = [&]() {
        for (float x : v)
            if (!std::isfinite(x)) return false;
        return true;
    };
    if (std::strcmp(form, "BF16") == 0) {
        if (type == kF32) {
            bool low_zero = true;
            for (float x : v)
                if (f32_bits(x) & 0xffffu) { low_zero = false; break; }
            if (low_zero) {
                if (!all_finite()) { c.error = name + " is F32 with non-finite values; refused rather than converted"; return c; }
                c.data.resize(v.size() * 2);
                for (size_t i = 0; i < v.size(); ++i) {
                    const uint16_t h = (uint16_t) (f32_bits(v[i]) >> 16);
                    std::memcpy(c.data.data() + 2 * i, &h, 2);
                }
                c.kind = 4;
                c.dst_bytes = c.data.size();
                c.rec.method = "f32->bf16: the values are BF16's (low 16 bits zero)";
                c.rec.exact = true;
                c.rec.max_abs_err = 0;
                return c;
            }
        }
        if (!compat_bf16) {
            const std::string what = type == kF32 ? "F32 with values that are not BF16" : tname;
            c.error = name + " is " + what + ", but the engine requires BF16; use --compat-bf16 (rounds to nearest-even)";
            return c;
        }
        if (!all_finite()) { c.error = name + ": cannot convert non-finite weights to BF16"; return c; }
        c.data.resize(v.size() * 2);
        bool exact = true;
        double err = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            const uint16_t h = fp32_to_bf16_rne(v[i]);
            std::memcpy(c.data.data() + 2 * i, &h, 2);
            const float got = bf16_to_fp32(h);
            if (got != v[i]) exact = false;
            err = std::max(err, std::fabs((double) got - (double) v[i]));
        }
        c.kind = 4;
        c.dst_bytes = c.data.size();
        c.rec.method = is_float(type) ? lower(tname) + "->bf16 round-to-nearest-even (--compat-bf16)"
                                      : "dequantize->bf16 round-to-nearest-even (--compat-bf16)";
        c.rec.exact = exact;
        c.rec.max_abs_err = err;
        return c;
    }
    if (std::strcmp(form, "F16") == 0) {
        if (type != kF32 && !compat_bf16) {
            c.error = name + " is " + tname + ", but the engine reads F16; use --compat-bf16 (rounds to nearest-even)";
            return c;
        }
        if (!all_finite()) { c.error = name + ": cannot convert non-finite weights to F16"; return c; }
        std::vector<uint16_t> h(v.size());
        bool exact = true;
        double err = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            h[i] = fp32_to_fp16_rne(v[i]);
            if ((h[i] & 0x7fffu) >= 0x7c00u) { c.error = name + ": a value is beyond F16's range, which the engine reads it as"; return c; }
            const float got = fp16_to_fp32(h[i]);
            if (got != v[i]) exact = false;
            err = std::max(err, std::fabs((double) got - (double) v[i]));
        }
        c.rec.exact = exact;
        c.rec.max_abs_err = err;
        if (type == kF32) {
            // the F32 bytes go into dense.bin as index kind 3, and the loader narrows them to F16 (nearest-even), the
            // form the PLE convolution kernel reads (#255, gopinath87607): 4 B/elem in, 2 B/elem out
            c.rec.method = "f32->f16 by the loader (index kind 3, round-to-nearest-even)";
            c.kind = 3;
            c.data.assign(raw, raw + nbytes);
            c.dst_bytes = nbytes / 2;
            return c;
        }
        c.rec.method = lower(tname) + "->f16 round-to-nearest-even (--compat-bf16)";
        c.kind = 5;
        c.data.resize(h.size() * 2);
        std::memcpy(c.data.data(), h.data(), c.data.size());
        c.dst_bytes = c.data.size();
        return c;
    }
    // form F32
    if (type != kF16 && type != kBF16 && !compat_bf16) {
        c.error = name + " is " + tname + ", but the engine reads F32; use --compat-bf16";
        return c;
    }
    c.kind = 2;
    c.data.resize(v.size() * 4);
    std::memcpy(c.data.data(), v.data(), c.data.size());
    c.dst_bytes = c.data.size();
    c.rec.method = lower(tname) + "->f32 widening";
    c.rec.exact = true;
    c.rec.max_abs_err = 0;
    return c;
}

// ---- the expert table --------------------------------------------------------------------------------------------
struct Where {
    size_t shard = 0;
    const TensorInfo* t = nullptr;
};

inline std::string base_name(const std::string& p) { return std::filesystem::path(p).filename().string(); }

/// native_experts.txt's text (v3, or v4 when a layer's roles sit in different shards), or an error.
/// iq_pack.py's expert_layout(): each role is found by name in whichever shard holds it, and its offset is absolute
/// in THAT shard (two shards do not start their data at the same byte; per-role data_start as in #255).
inline bool expert_table(const GgufModel& m, std::string& text, int64_t& n_layers_out, int64_t& n_expert_out,
                         uint64_t& total_out, int& n_split_out, std::string& err) {
    const int64_t max_trunk = trunk_layer_count(m);
    int64_t n_layers = 0;
    bool any = false;
    for (size_t s = 0; s < m.size(); ++s)
        for (const auto& t : m.shard(s).tensors())
            if (is_expert(t.name)) {
                const int64_t l = blk_index(t.name);
                if (l < 0 || (max_trunk > 0 && l >= max_trunk)) continue;
                any = true;
                n_layers = std::max<int64_t>(n_layers, 1 + l);
            }
    if (!any) { err = "the model has no expert tensors (blk.N.ffn_{gate,up,down}_exps.weight)"; return false; }
    const TensorInfo* r0 = m.find("blk.0.ffn_gate_inp.weight");
    if (r0 == nullptr || r0->shape.size() < 2) { err = "blk.0.ffn_gate_inp.weight (the router) is missing"; return false; }
    const uint64_t n_expert = r0->shape[1];
    for (int64_t l = 0; l < n_layers; ++l) {
        const TensorInfo* r = m.find("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
        if (r == nullptr || r->shape.size() < 2 || r->shape[1] != n_expert) {
            err = "the routers disagree on the expert count; a per-layer pruned model cannot be packed";
            return false;
        }
    }
    static const char* roles[3] = {"gate", "up", "down"};
    const std::string src = base_name(m.shard(0).path());
    std::string lines;
    uint64_t offset = 0;
    int n_split = 0;
    std::vector<int64_t> split_layers;
    for (int64_t l = 0; l < n_layers; ++l) {
        Where w[3];
        std::string missing;
        for (int r = 0; r < 3; ++r) {
            const std::string n = "blk." + std::to_string(l) + ".ffn_" + roles[r] + "_exps.weight";
            w[r].t = m.find(n, &w[r].shard);
            if (w[r].t == nullptr) missing += (missing.empty() ? "" : ", ") + n;
        }
        if (!missing.empty()) { err = "layer " + std::to_string(l) + ": missing " + missing; return false; }
        uint64_t per[3];
        for (int r = 0; r < 3; ++r) {
            const TensorInfo& t = *w[r].t;
            const uint64_t bytes = tensor_payload_bytes(t);
            if (bytes == 0 || t.shape.size() != 3 || t.shape[2] != n_expert) {
                err = "layer " + std::to_string(l) + ": an expert tensor is not [*, *, " + std::to_string(n_expert) +
                      "] of whole blocks";
                return false;
            }
            if (t.type == kNVFP4) {
                err = "layer " + std::to_string(l) + ": NVFP4 experts need experts.bin (their scale tails), which this "
                      "port does not write";
                return false;
            }
            per[r] = bytes / n_expert;
        }
        if (per[0] != per[1] || w[0].t->type != w[1].t->type) {
            err = "layer " + std::to_string(l) + ": gate and up differ in type";
            return false;
        }
        const uint64_t blob = per[0] + per[1] + per[2];
        std::string files[3];
        for (int r = 0; r < 3; ++r) files[r] = w[r].shard == 0 ? std::string() : base_name(m.shard(w[r].shard).path());
        std::string column;
        if (files[0] == files[1] && files[1] == files[2]) column = files[0];
        else {
            column = files[0] + "," + files[1] + "," + files[2];
            ++n_split;
            split_layers.push_back(l);
        }
        char b[256];
        std::snprintf(b, sizeof b, "%lld %u %u %llu %llu %llu %llu %llu", (long long) l, w[0].t->type, w[2].t->type,
                      (unsigned long long) offset, (unsigned long long) blob,
                      (unsigned long long) (m.shard(w[0].shard).data_start() + w[0].t->offset),
                      (unsigned long long) (m.shard(w[1].shard).data_start() + w[1].t->offset),
                      (unsigned long long) (m.shard(w[2].shard).data_start() + w[2].t->offset));
        lines += b;
        if (!column.empty()) lines += " " + column;
        lines += "\n";
        offset += blob * n_expert;
    }
    char head[512];
    if (n_split)
        std::snprintf(head, sizeof head,
                      "# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                      "[shard | gate,up,down] (n_expert %llu, total %llu; absolute offsets in %s, or in the named shard "
                      "beside it - per role where the column is gate,up,down)\n",
                      (unsigned long long) n_expert, (unsigned long long) offset, src.c_str());
    else
        std::snprintf(head, sizeof head,
                      "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] "
                      "(n_expert %llu, total %llu; absolute offsets in %s, or in the named shard beside it)\n",
                      (unsigned long long) n_expert, (unsigned long long) offset, src.c_str());
    text = head + lines;
    n_layers_out = n_layers;
    n_expert_out = (int64_t) n_expert;
    total_out = offset;
    n_split_out = n_split;
    return true;
}

// ---- the whole pack -------------------------------------------------------------------------------------------
struct Options {
    std::string gguf;            // the model's shard 1
    std::string out;             // the pack directory
    bool compat_bf16 = false;
};

inline std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char ch : s) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += ch; }
        else if ((unsigned char) ch < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", (unsigned) ch); o += b; }
        else o += ch;
    }
    return o + "\"";
}
inline std::string json_num(double x) {
    char b[64];
    std::snprintf(b, sizeof b, "%.17g", x);
    return b;
}

inline bool write_file(const std::filesystem::path& p, const std::string& text, std::string& err) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(text.data(), (std::streamsize) text.size());
    f.close();
    if (!f) { err = "cannot write " + p.string(); return false; }
    return true;
}

/// Makes the pack.  `log` gets the progress lines; `err` the reason when it returns false.  Nothing in the pack
/// directory changes before every check has passed; native_experts.txt (the completion mark) is removed before the
/// other files are replaced and written again last, so a pack stopped part-way is never taken as finished.
inline bool make_pack(const Options& o, std::string& log, std::string& err) {
    namespace fs = std::filesystem;
    auto say = [&](const std::string& s) { log += s + "\n"; };
    std::unique_ptr<GgufModel> mp;
    try {
        mp = std::make_unique<GgufModel>(gguf_split_paths(o.gguf));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const GgufModel& m = *mp;
    if (m.size() > 1 && fs::path(m.shard(0).path()) != fs::path(o.gguf)) {
        err = o.gguf + " is not the model's shard 1 (" + base_name(m.shard(0).path()) + "): pass shard 1, as --native takes it";
        return false;
    }
    const MetaValue* arch = m.meta().get("general.architecture");
    if (arch == nullptr || arch->s != "qwen4exp") {
        err = "the model's architecture is '" + std::string(arch ? arch->s : "") + "'; a pack is for `strata`, which runs "
              "qwen4exp (Qwen3.8-Flash-Next) only (strata-poly reads its models' GGUFs as they are)";
        return false;
    }
    if (m.size() > 1) {
        std::string names;
        for (size_t s = 0; s < m.size(); ++s) names += (s ? ", " : "") + base_name(m.shard(s).path());
        say("model shards: " + names);
    }
    for (size_t s = 0; s < m.size(); ++s)
        for (const auto& t : m.shard(s).tensors())
            if (!m.in_bounds(t, s)) {
                err = base_name(m.shard(s).path()) + ": unsupported or truncated tensor " + t.name;
                return false;
            }
    // the expert table first: a model that cannot be packed is refused before any file of the pack changes
    std::string experts_text;
    int64_t n_layers = 0, n_expert = 0;
    uint64_t experts_total = 0;
    int n_split = 0;
    if (!expert_table(m, experts_text, n_layers, n_expert, experts_total, n_split, err)) return false;
    const fs::path out(o.out);
    std::error_code ec;
    fs::create_directories(out, ec);
    if (!fs::is_directory(out)) { err = "cannot make the pack directory " + o.out; return false; }
    if (fs::exists(out / "experts.bin")) {
        err = (out / "experts.bin").string() + " exists: the engine would read it instead of the GGUF.  This packer "
              "neither writes nor checks experts.bin; move it away first";
        return false;
    }

    // Model geometry (for splitting Qwen4 fused tensors into canonical pack tensors; miniature test GGUFs without
    // geometry keys fall back to the default QFN geometry with the discovered expert layer count)
    core::ModelGeometry geom;
    if (m.meta().get("qwen4exp.block_count") != nullptr) {
        const std::string gerr = read_geometry(m.meta(), geom);
        if (!gerr.empty()) { err = gerr; return false; }
    } else {
        geom.n_layers = n_layers;
    }

    // the non-expert tensors, in shard and file order (iq_pack.py's index_standalone).
    // Fused Qwen4 tensors (hc_*_down_inject, ssm_beta_alpha, attn_qkv_gate) are split cleanly along ne1
    // into their canonical pair of tensors so every engine path sees one uniform layout.
    struct Todo {
        size_t shard;
        const TensorInfo* t;
        std::string out_name;
        uint64_t row_off;    // byte offset inside t's payload
        uint64_t nbytes;     // byte length of this slice
        uint64_t ne0;
        uint64_t ne1;        // 0 for 1-D
        bool native;
    };
    std::vector<Todo> todo;
    std::vector<std::string> problems;
    auto push_entry = [&](size_t s, const TensorInfo& t, const std::string& out_name,
                          uint64_t row_off, uint64_t nbytes, uint64_t ne0, uint64_t ne1) {
        const char* form = form_of(out_name);
        const bool native = !is_float(t.type) && (form == nullptr || native_ple_key(out_name, t.type));
        if (!is_float(t.type) && !native && !o.compat_bf16) {
            const std::string label = out_name == t.name ? out_name : (out_name + " (from " + t.name + ")");
            problems.push_back(label + " is " + t.type_name() + ", but the engine requires " + form + "; use --compat-bf16");
        }
        todo.push_back({s, &t, out_name, row_off, nbytes, ne0, ne1, native});
    };
    for (size_t s = 0; s < m.size(); ++s)
        for (const auto& t : m.shard(s).tensors()) {
            if (is_expert(t.name) || not_in_pack(t.name)) continue;
            const int64_t bl = blk_index(t.name);
            if (bl >= 0 && bl >= n_layers) continue;   // skip embedded MTP (nextn) blocks
            if (t.shape.size() > 2) {
                err = "tensor " + t.name + " has " + std::to_string(t.shape.size()) + " dimensions; the index holds two";
                return false;
            }
            const std::string role = role_of(t.name);
            const std::string pref = bl >= 0 ? ("blk." + std::to_string(bl) + ".") : std::string();
            int be = 0, bb = 0;
            const uint64_t ne0 = t.shape[0];
            const uint64_t ne1 = t.shape.size() > 1 ? t.shape[1] : 0;
            if (bl >= 0 && t.shape.size() == 2 && block_geometry(t.type, be, bb) && ne0 % (uint64_t) be == 0) {
                const uint64_t row_bytes = (ne0 / (uint64_t) be) * (uint64_t) bb;
                auto try_split = [&](const char* fused, const char* name_a, const char* name_b,
                                     uint64_t rows_a, uint64_t rows_b) -> bool {
                    if (role != fused || ne1 != rows_a + rows_b) return false;
                    push_entry(s, t, pref + name_a, 0, rows_a * row_bytes, ne0, rows_a);
                    push_entry(s, t, pref + name_b, rows_a * row_bytes, rows_b * row_bytes, ne0, rows_b);
                    return true;
                };
                if (try_split("hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight",
                              (uint64_t) geom.hc_lr, (uint64_t) geom.hc)) continue;
                if (try_split("hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight",
                              (uint64_t) geom.hc_lr, (uint64_t) geom.hc)) continue;
                if (try_split("ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight",
                              (uint64_t) geom.ssm_v_heads, (uint64_t) geom.ssm_v_heads)) continue;
                if (try_split("attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight",
                              (uint64_t) geom.ssm_conv_channels, (uint64_t) geom.ssm_value_dim)) continue;
            }
            const uint64_t norm_ne1 = (role == "ffn_gate_inp_shexp.weight" && ne1 == 1) ? 0 : ne1;
            push_entry(s, t, t.name, 0, tensor_payload_bytes(t), ne0, norm_ne1);
        }
    if (!problems.empty()) {
        for (size_t i = 0; i < problems.size() && i < 8; ++i) err += (i ? "\n" : "") + problems[i];
        if (problems.size() > 8) err += "\n... and " + std::to_string(problems.size() - 8) + " more";
        return false;
    }

    std::vector<std::vector<std::string>> rows;
    uint64_t at = 0;
    int served = 0;
    std::string records, compat_list;
    int n_rec = 0, n_exact = 0, n_compat = 0;
    uint64_t compat_bytes = 0;
    double worst = 0;
    std::vector<std::string> narrowed;
    {
        std::ofstream fo(out / "dense.bin.tmp", std::ios::binary | std::ios::trunc);
        if (!fo) { err = "cannot write " + (out / "dense.bin.tmp").string(); return false; }
        static const char zeros[kAlign] = {};
        for (const Todo& d : todo) {
            const TensorInfo& t = *d.t;
            const std::string ne0_s = std::to_string(d.ne0);
            const std::string ne1_s = std::to_string(d.ne1);
            if (d.native) {
                ++served;
                rows.push_back({d.out_name, "0", "0", "0", "0", "0", "0", ne0_s, ne1_s, "8", "0", "32", "0", "0", "0", "0", "0", "0", "0"});
                continue;
            }
            const uint64_t nbytes = d.nbytes;
            const uint64_t elems = d.ne0 * (d.ne1 > 0 ? d.ne1 : 1);
            const uint8_t* raw = m.shard(d.shard).tensor_data(t) + d.row_off;
            Converted c = convert(d.out_name, t.type, raw, nbytes, elems, o.compat_bf16);
            if (!c.error.empty()) {
                fo.close();
                fs::remove(out / "dense.bin.tmp", ec);
                err = c.error;
                return false;
            }
            if (c.converted) {
                ++n_rec;
                n_exact += c.rec.exact;
                worst = std::max(worst, c.rec.max_abs_err);
                records += std::string(n_rec > 1 ? ",\n" : "") + "  {\"name\": " + json_str(d.out_name) +
                           ", \"shard\": " + json_str(base_name(m.shard(d.shard).path())) +
                           ", \"src_type\": " + json_str(c.rec.src_type) + ", \"dst_type\": " + json_str(c.rec.dst_type) +
                           ", \"method\": " + json_str(c.rec.method) + ", \"exact\": " + (c.rec.exact ? "true" : "false") +
                           ", \"max_abs_err\": " + json_num(c.rec.max_abs_err) +
                           ", \"source_sha256\": " + json_str(sha256_hex(raw, (size_t) nbytes)) + "}";
                if (c.rec.method.find("--compat-bf16") != std::string::npos) {
                    ++n_compat;
                    compat_bytes += c.data.size();
                    compat_list += std::string(n_compat > 1 ? ",\n" : "") + "    {\"name\": " + json_str(d.out_name) +
                                   ", \"source_type\": " + json_str(t.type_name()) +
                                   ", \"bytes\": " + std::to_string(c.data.size()) + "}";
                }
                if (c.rec.dst_type == "F16") narrowed.push_back(d.out_name + " (" + c.rec.method + ")");
            }
            rows.push_back({d.out_name, "0", std::to_string(c.kind), std::to_string(at), std::to_string(c.data.size()), "0",
                            std::to_string(c.dst_bytes), ne0_s, ne1_s, "0", "0", "1", "0", "0", "0", "0", "0", "0", "0"});
            fo.write((const char*) c.data.data(), (std::streamsize) c.data.size());
            const uint64_t pad = (kAlign - c.data.size() % kAlign) % kAlign;
            fo.write(zeros, (std::streamsize) pad);
            at += c.data.size() + pad;
        }
        fo.close();
        if (!fo) {
            fs::remove(out / "dense.bin.tmp", ec);
            err = "writing " + (out / "dense.bin.tmp").string() + " failed (disk full?)";
            return false;
        }
    }
    // index.txt: dst_off from dst_bytes at the index's alignment (iq_pack.py's write_index)
    uint64_t pool = 0;
    for (auto& r : rows) {
        r[5] = std::to_string(pool);
        pool += (std::stoull(r[6]) + kAlign - 1) / kAlign * kAlign;
    }
    std::string index = "# strata pack index v3 -- generated by strata-pack (native experts) from " +
                        base_name(m.shard(0).path()) + "\n# align " + std::to_string(kAlign) + " pool " +
                        std::to_string(pool) + " tensors " + std::to_string(rows.size()) + "\n";
    for (const auto& r : rows) {
        for (size_t i = 0; i < r.size(); ++i) index += (i ? " " : "") + r[i];
        index += "\n";
    }
    std::string shards;
    for (size_t s = 0; s < m.size(); ++s)
        shards += std::string(s ? ", " : "") + "{\"name\": " + json_str(base_name(m.shard(s).path())) +
                  ", \"size\": " + std::to_string(m.shard(s).file_size()) + "}";
    const std::string conv = "{\n \"schema\": 1,\n \"tool\": \"strata-pack\",\n \"compat_bf16\": " +
                             std::string(o.compat_bf16 ? "true" : "false") + ",\n \"source_shards\": [" + shards +
                             "],\n \"tensors\": [\n" + records + (n_rec ? "\n" : "") + " ]\n}\n";
    if (!write_file(out / "index.txt.tmp", index, err) || !write_file(out / "conversions.json.tmp", conv, err) ||
        !write_file(out / "native_experts.txt.tmp", experts_text, err)) {
        for (const char* n : {"dense.bin.tmp", "index.txt.tmp", "conversions.json.tmp", "native_experts.txt.tmp"})
            fs::remove(out / n, ec);
        return false;
    }
    // published together, the completion mark first out and last in
    fs::remove(out / "native_experts.txt", ec);
    fs::rename(out / "dense.bin.tmp", out / "dense.bin", ec);
    if (!ec) fs::rename(out / "index.txt.tmp", out / "index.txt", ec);
    if (!ec) fs::rename(out / "conversions.json.tmp", out / "conversions.json", ec);
    if (ec) { err = "publishing the pack failed: " + ec.message(); return false; }
    char line[256];
    std::snprintf(line, sizeof line, "index.txt: %zu tensors, %d served natively, 0 in extra.bin, arena %.2f GiB",
                  rows.size(), served, (double) pool / (1024.0 * 1024.0 * 1024.0));
    say(line);
    if (n_rec) {
        std::snprintf(line, sizeof line, "conversions.json: %d tensors converted to the engine's form (%d exact, %d rounded; "
                      "max |err| %.3g)", n_rec, n_exact, n_rec - n_exact, worst);
        say(line);
        for (const auto& n : narrowed) say("narrowed to F16 by the loader: " + n);
    }
    if (o.compat_bf16) {
        const std::string cj = "{\n  \"source\": " + json_str(fs::absolute(o.gguf).string()) +
                               ",\n  \"rounding\": \"nearest-even\",\n  \"tensors\": [\n" + compat_list +
                               (n_compat ? "\n" : "") + "  ]\n}\n";
        if (!write_file(out / "compat-bf16.json", cj, err)) return false;
        std::snprintf(line, sizeof line, "compat-bf16: %d tensors, %.2f GiB; expert and PLE table bytes unchanged", n_compat,
                      (double) compat_bytes / (1024.0 * 1024.0 * 1024.0));
        say(line);
    }
    if (n_split) say(std::to_string(n_split) + " layer(s) have their gate/up/down in different shards: native_experts.txt v4");
    fs::rename(out / "native_experts.txt.tmp", out / "native_experts.txt", ec);
    if (ec) { err = "publishing native_experts.txt failed: " + ec.message(); return false; }
    std::snprintf(line, sizeof line, "native_experts.txt: %lld layers, %lld experts each, %.2f GiB of experts read from the GGUF",
                  (long long) n_layers, (long long) n_expert, (double) experts_total / (1024.0 * 1024.0 * 1024.0));
    say(line);
    return true;
}

}  // namespace strata::pack
