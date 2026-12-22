// src/poly/kv_rules.hpp - Pro-Strata: which attention caches (--kv) and whether --cache-bias each model type takes, in one
// place (the operator, 20 November 2026: KV QUANT and CACHE BIAS for every model Pro-Strata runs, as llama.cpp's cache
// setting is, with PROMPIT asking the engine rather than keeping lists of its own).
//
// Engine::open's refusals, each engine's refusal of a cache its heads cannot keep (load_geometry) and `strata-poly
// --plan` all ask the functions below, so what --plan says a model takes is what a load takes, word for word.  Pure: no
// file, no device, the C++ library only, so poly_kv_rules_test runs it on the host as poly_tight_test runs tight.hpp.
#pragma once

#include <string>
#include <vector>

namespace strata::poly {

/// The attention caches' storing format, opt-in via --kv.  q8_0 is ggml's blocks (one fp16 scale a 32-value
/// block of int8 codes) and reads them back element by element; int8 is the same rule with the codes and the
/// deltas in two arrays, which a reader can take four codes to a load, and int8k keeps only the keys' side
/// quantized.  q8_0 is qwen35moe's; int8 and int8k are Gemma 4's - the two readers are not the same arithmetic,
/// so a model has one or the other rather than a choice between them.  Auto is resolved from model
/// geometry before allocation on Metal; other backends default to fp16.
/// q4_0 (Pro-Strata, 15 November 2026) keeps keys and values as ggml's Q4_0 blocks (one fp16 scale a 32-value block,
/// two 4-bit codes a byte) after a 256-point Hadamard rotation of each head, as `strata --kv q4_0` does
/// (include/strata/kernels/kv_q4.hpp); k8v4 keeps the keys as q8_0 and the values as that rotated q4_0.  Both are
/// qwen35moe's, with heads of 256 values, and not Metal's.  Inkling 2 (25 November 2026) keeps q8_0, q4_0 and k8v4 in
/// the same blocks, with no rotation (llama.cpp's q4_0 cache), and none of them on Metal.
enum class KvFmt { kAuto = -1, kFp16 = 0, kQ8_0 = 1, kInt8 = 2, kInt8K = 3, kQ4_0 = 4, kK8V4 = 5 };

/// The formats with q8_0's or q4_0's blocks on a side: what the Qwen35 caches and attention read per side.
inline bool kv_blocks(KvFmt f) { return f == KvFmt::kQ8_0 || f == KvFmt::kQ4_0 || f == KvFmt::kK8V4; }
inline bool kv_keys_q4(KvFmt f) { return f == KvFmt::kQ4_0; }
inline bool kv_values_q4(KvFmt f) { return f == KvFmt::kQ4_0 || f == KvFmt::kK8V4; }
/// The name --kv takes for a format, as the start-up line says it.
inline const char* kv_name(KvFmt f) {
    switch (f) {
    case KvFmt::kFp16: return "fp16";
    case KvFmt::kQ8_0: return "q8_0";
    case KvFmt::kInt8: return "int8";
    case KvFmt::kInt8K: return "int8k";
    case KvFmt::kQ4_0: return "q4_0";
    case KvFmt::kK8V4: return "k8v4";
    default: return "auto";
    }
}

/// Every format --kv names, in the order --plan lists them.
inline constexpr KvFmt kKvNamed[] = {KvFmt::kFp16, KvFmt::kQ8_0, KvFmt::kInt8, KvFmt::kInt8K, KvFmt::kQ4_0, KvFmt::kK8V4};

/// Clover is a qwen35moe model trained to also guess a block of tokens at once: the same engine (Qwen35).
inline bool arch_qwen35(const std::string& name) { return name == "qwen35moe" || name == "clover_moe"; }
/// Inkling 2 under both layouts (Inkling2).  Its own attention reads q8_0 and q4_0 blocks on either side
/// (inkling2_kernels.cu; q4_0 unrotated, as llama.cpp's cache is), and its router takes the cache bias on its pick
/// (Inkling2::route_biased()).  Not Metal's: its kernels are CUDA's and HIP's.
inline bool arch_inkling(const std::string& name) { return name == "inkling2" || name == "inkling2_loop"; }

/// The model types Engine::open has an engine for (its make()); GLM 5.3 Flash under both spellings (Unsloth's has no
/// hyphen) and Inkling 2 under both layouts (Unsloth's looped inkling2, mainline llama.cpp's inkling2_loop).  A type
/// added to make() is added here, or Engine::open refuses it before make() is reached.
inline bool arch_runs(const std::string& name) {
    return arch_qwen35(name) || name == "glm5-next" || name == "glm5next" || name == "gemma4" || name == "deepseek4" ||
           name == "lfm2moe" || name == "flint" || name == "kolibri1" || name == "inkling2" || name == "inkling2_loop" ||
           name == "nemochonk";
}

/// What Engine::open says of a model it has no engine for.
inline std::string arch_refusal(const std::string& model, const std::string& name) {
    return model + " is a '" + name + "' model, which this engine does not run";
}

/// Engine::open's refusals by model type, word for word and in its order: "" when a model of this type takes the
/// format and the bias.  The format's fit to the model's heads is kv_shape_refusal's.
inline std::string kv_type_refusal(const std::string& name, KvFmt fmt, float cache_bias, bool metal) {
    const bool qwen35 = arch_qwen35(name), inkling = arch_inkling(name), nemochonk = (name == "nemochonk");
    if (fmt == KvFmt::kQ8_0 && !qwen35 && !inkling && !nemochonk && name != "kolibri1" && name != "flint" && name != "lfm2moe")
        return "--kv q8_0 is supported for qwen35moe, inkling2, nemochonk, kolibri1, flint and lfm2moe models in v1; "
               "this is a '" + name + "' model";
    if (metal && inkling && kv_blocks(fmt))
        return std::string("--kv ") + kv_name(fmt) + " is not built for Metal for Inkling 2; use fp16";
    if (metal && nemochonk && kv_blocks(fmt))
        return std::string("--kv ") + kv_name(fmt) + " is not built for Metal for NemoChonk; use fp16";
    // int8 and int8k are Gemma 4's: their readers are not the arithmetic q8_0's are, so a model takes one
    // family or the other rather than a choice between them.
    if (name != "gemma4" && (fmt == KvFmt::kInt8 || fmt == KvFmt::kInt8K))
        return "--kv int8 and --kv int8k are Gemma 4's; for a qwen35moe or kolibri1 model use "
               "--kv q8_0 (this is a '" + name + "' model)";
    // q4_0 and k8v4 are read only by Qwen35's, Inkling 2's, and NemoChonk's attention
    if ((fmt == KvFmt::kQ4_0 || fmt == KvFmt::kK8V4) && !qwen35 && !inkling && !nemochonk)
        return std::string("--kv ") + kv_name(fmt) + " is supported for qwen35moe, inkling2 and nemochonk models; "
               "this is a '" + name + "' model (q8_0 halves the cache for kolibri1, flint and "
               "lfm2moe, int8 for gemma4)";
    if (metal && (fmt == KvFmt::kQ4_0 || fmt == KvFmt::kK8V4))
        return std::string("--kv ") + kv_name(fmt) + " is not built for Metal; use q8_0";
    // Phase 1 convergence: every architecture strata-poly runs applies --cache-bias in its own router space while
    // computing expert weights from the unbiased scores (Engine::route(..., const CacheBias*)).
    (void) cache_bias;
    return {};
}

/// A model's attention as its engine reads it from the header; 0 where the header says nothing.
struct KvShape {
    int kv_heads = 0;   ///< key heads of an attention layer
    int head = 0;       ///< values in a head (a key's and a value's, which every engine here requires equal)
    int head_swa = 0;   ///< Gemma 4: values in a sliding-window layer's head
};

/// The refusals of a format a model's heads cannot keep, word for word as each engine's load_geometry says them
/// (qwen35.cpp, kolibri1.cpp, lfm2moe.cpp, gemma4.cpp): "" when they can.  Flint requires heads of a multiple of 32
/// values whatever the cache, so q8_0 always fits it; GLM 5.3 Flash and DeepSeek keep fp16 only (kv_type_refusal).
inline std::string kv_shape_refusal(const std::string& name, KvFmt fmt, const KvShape& s) {
    if (arch_qwen35(name) || name == "nemochonk") {
        if (fmt == KvFmt::kQ8_0 && (s.kv_heads * s.head) % 32 != 0)
            return "--kv q8_0 needs n_kv*head_dim to be a multiple of 32 (ggml QK8_0); this model "
                   "has " + std::to_string(s.kv_heads * s.head);
        // q4_0 and k8v4 rotate each head with the 256-point Hadamard transform before its 4-bit codes are taken
        if ((kv_keys_q4(fmt) || kv_values_q4(fmt)) && s.head != 256)
            return std::string("--kv ") + kv_name(fmt) + " needs heads of 256 values (its "
                   "rotation's size); this model's have " + std::to_string(s.head) + "; use q8_0";
    } else if (arch_inkling(name)) {
        // its readers find a value's block by its place in the row and keep a head's values in whole blocks
        if (kv_blocks(fmt) && (s.head % 32 != 0 || (s.kv_heads * s.head) % 32 != 0))
            return std::string("--kv ") + kv_name(fmt) + " needs heads of a multiple of 32 values; this model's have " +
                   std::to_string(s.head);
    } else if (name == "kolibri1" || name == "lfm2moe") {
        if (fmt == KvFmt::kQ8_0 && (s.kv_heads * s.head) % 32 != 0)
            return "unsupported model: --kv q8_0 needs n_kv * head_dim to be a multiple of 32";
    } else if (name == "gemma4") {
        // --kv int8's score readers give a lane a run of values that is a whole number of dp4a steps and lies inside
        // one 32-value block, so a head is 64 values (8 lanes over it, attn_score_q8_kernel<8, 8>) or 128 and up (a
        // lane a warp step).  Both of this architecture's heads are read, so both are asked.
        if (fmt == KvFmt::kInt8 || fmt == KvFmt::kInt8K)
            for (int d : {s.head, s.head_swa})
                if (d % 32 != 0 || (d != 64 && d < 128))
                    return "unsupported model: --kv int8 needs a head of 64 values or of 128 and up (its readers give "
                           "a lane a dp4a step of four codes); a head of this model is " + std::to_string(d) + " values";
    }
    return {};
}

/// Every refusal of these options for this model, in the order a load meets them: Engine::open's by type, its
/// no-engine refusal, then the engine's by heads.  "" when a load takes them.
inline std::string kv_refusal(const std::string& model, const std::string& name, const KvShape& s, KvFmt fmt,
                              float cache_bias, bool metal) {
    std::string why = kv_type_refusal(name, fmt, cache_bias, metal);
    if (why.empty() && !arch_runs(name)) why = arch_refusal(model, name);
    if (why.empty()) why = kv_shape_refusal(name, fmt, s);
    return why;
}

/// What --plan says of a model: the --kv names it takes, its 8-bit cache (kAuto: none) and whether it takes
/// --cache-bias.
struct KvPlan {
    std::vector<KvFmt> kv;
    KvFmt kv8 = KvFmt::kAuto;
    bool cache_bias = false;
    bool dflash = false;   ///< takes a separate DFlash/DSpark draft file (--draft-model): Inkling 2's (Inkling2::load_dspark_shape)
};

inline KvPlan kv_plan(const std::string& name, const KvShape& s, bool metal) {
    KvPlan p;
    for (KvFmt f : kKvNamed)
        if (kv_type_refusal(name, f, 0.f, metal).empty() && kv_shape_refusal(name, f, s).empty()) p.kv.push_back(f);
    // the 8-bit cache: q8_0 where the type keeps it, else Gemma 4's int8 (int8k quantizes the keys' side only)
    for (KvFmt f : {KvFmt::kQ8_0, KvFmt::kInt8})
        for (KvFmt have : p.kv)
            if (have == f && p.kv8 == KvFmt::kAuto) p.kv8 = f;
    p.cache_bias = arch_runs(name) && kv_type_refusal(name, KvFmt::kFp16, 1.f, metal).empty();
    p.dflash = arch_inkling(name) && !metal;
    return p;
}

/// --plan's lines (the contract PROMPIT reads: one line a key, in this order, keys lowercase; a refusal only when the
/// given options would be refused at load).
inline std::vector<std::string> kv_plan_lines(const std::string& model, const std::string& name, const KvShape& s,
                                              KvFmt fmt, float cache_bias, bool metal) {
    const KvPlan p = kv_plan(name, s, metal);
    std::string kv = "plan: kv";
    for (KvFmt f : p.kv) kv += std::string(" ") + kv_name(f);
    std::vector<std::string> out = {"plan: model " + name + " strata-poly", kv};
    if (p.kv8 != KvFmt::kAuto) out.push_back(std::string("plan: kv8 ") + kv_name(p.kv8));
    out.push_back(std::string("plan: cache-bias ") + (p.cache_bias ? "yes" : "no"));
    // the draft files it takes (a key a reader that does not know it ignores); absent where it takes none
    if (p.dflash) out.push_back("plan: draft dflash");
    if (arch_runs(name)) out.push_back("plan: batch 8");
    std::string why = kv_refusal(model, name, s, fmt, cache_bias, metal);
    for (char& c : why)
        if (c == '\n' || c == '\r') c = ' ';
    if (!why.empty()) out.push_back("plan: refuse " + why);
    return out;
}

}  // namespace strata::poly
