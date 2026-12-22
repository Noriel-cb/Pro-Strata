// src/poly/kv_rules_test.cpp - Pro-Strata: kv_rules.hpp on the host, no model and no device.
//
//   c++ -std=c++20 -I src/poly src/poly/kv_rules_test.cpp -o kv_rules_test && ./kv_rules_test
//
// Cases:
//   1. every model type Engine::open runs: the --kv names --plan lists, its 8-bit cache and the cache bias, at the heads
//      each ships with (Qwen3.6-35B-A3B 2 x 256, Gemma 4 26B 512 / 256, and so on), off Metal and on it
//   2. the heads: a q8_0 that does not fill 32-value blocks, q4 on heads not of 256 values, Gemma 4's int8 on a head
//      under 128 that is not 64: left out of the list, refused in the engine's words
//   3. the words: each refusal Engine::open and the engines said before this file, character for character
//   4. one rule: a format is listed exactly when nothing refuses it, so the list and a load cannot disagree
//   5. the lines: the contract's order, one key a line, a refusal only when the options are refused

#include "kv_rules.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0, checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failed;
        std::printf("FAIL %s\n", what);
    }
}

std::string names(const std::vector<KvFmt>& v) {
    std::string s;
    for (KvFmt f : v) s += std::string(s.empty() ? "" : " ") + kv_name(f);
    return s;
}

struct Type {
    const char* arch;
    KvShape shape;
    const char* kv;        // off Metal
    const char* kv_metal;  // on Metal
    const char* kv8;       // "" for none, off Metal
    const char* kv8_metal; // on Metal
    bool bias;          // off Metal
    bool bias_metal;
};

// The heads each type ships with: Qwen3.6-35B-A3B 2 key heads of 256; Gemma 4 26B 512 (full) and 256 (sliding);
// Kolibri, LFM2 and Flint as their files say (any multiple of 32 fills q8_0's blocks).
const Type kTypes[] = {
    {"qwen35moe", {2, 256, 0}, "fp16 q8_0 q4_0 k8v4", "fp16 q8_0", "q8_0", "q8_0", true, true},
    {"clover_moe", {2, 256, 0}, "fp16 q8_0 q4_0 k8v4", "fp16 q8_0", "q8_0", "q8_0", true, true},
    {"kolibri1", {4, 128, 0}, "fp16 q8_0", "fp16 q8_0", "q8_0", "q8_0", true, true},
    {"flint", {4, 128, 0}, "fp16 q8_0", "fp16 q8_0", "q8_0", "q8_0", true, true},
    {"lfm2moe", {8, 64, 0}, "fp16 q8_0", "fp16 q8_0", "q8_0", "q8_0", true, true},
    {"gemma4", {0, 512, 256}, "fp16 int8 int8k", "fp16 int8 int8k", "int8", "int8", true, true},
    {"glm5next", {0, 0, 0}, "fp16", "fp16", "", "", true, true},
    {"glm5-next", {0, 0, 0}, "fp16", "fp16", "", "", true, true},
    {"deepseek4", {0, 128, 0}, "fp16", "fp16", "", "", true, true},
    // Inkling 2 Mini: Unsloth's looped layout (inkling2) and mainline llama.cpp's (inkling2_loop), 8 key heads of 128;
    // its q8_0 and q4_0 caches and its cache bias are CUDA's and HIP's, not Metal's (the bias is: it is the router's)
    {"inkling2", {8, 128, 0}, "fp16 q8_0 q4_0 k8v4", "fp16", "q8_0", "", true, true},
    {"inkling2_loop", {8, 128, 0}, "fp16 q8_0 q4_0 k8v4", "fp16", "q8_0", "", true, true},
    {"nemochonk", {1, 256, 0}, "fp16 q8_0 q4_0 k8v4", "fp16", "q8_0", "", true, true},
};

}  // namespace

int main() {
    // 1. every model type Engine::open runs
    for (const Type& t : kTypes) {
        for (bool metal : {false, true}) {
            const KvPlan p = kv_plan(t.arch, t.shape, metal);
            const std::string want = metal ? t.kv_metal : t.kv;
            const std::string what = std::string(t.arch) + (metal ? " (Metal)" : "");
            check(arch_runs(t.arch), (what + ": runs").c_str());
            check(names(p.kv) == want, (what + ": kv " + names(p.kv) + ", want " + want).c_str());
            check(std::string(p.kv8 == KvFmt::kAuto ? "" : kv_name(p.kv8)) == (metal ? t.kv8_metal : t.kv8),
                  (what + ": kv8").c_str());
            check(p.cache_bias == (metal ? t.bias_metal : t.bias), (what + ": cache-bias").c_str());
        }
    }
    check(!arch_runs("llama") && !arch_runs("qwen4exp") && !arch_runs("") && !arch_runs("Qwen35moe"),
          "a type with no engine here does not run");

    // 2. the heads
    {
        KvPlan p = kv_plan("qwen35moe", {2, 128, 0}, false);
        check(names(p.kv) == "fp16 q8_0" && p.kv8 == KvFmt::kQ8_0, "qwen35moe, heads of 128: no q4");
        p = kv_plan("qwen35moe", {1, 80, 0}, false);
        check(names(p.kv) == "fp16" && p.kv8 == KvFmt::kAuto, "qwen35moe, 1 x 80: no q8_0, no kv8");
        p = kv_plan("kolibri1", {1, 80, 0}, false);
        check(names(p.kv) == "fp16" && p.kv8 == KvFmt::kAuto, "kolibri1, 1 x 80: no q8_0");
        p = kv_plan("lfm2moe", {3, 48, 0}, false);
        check(names(p.kv) == "fp16", "lfm2moe, 3 x 48 = 144, not a multiple of 32: no q8_0");
        p = kv_plan("gemma4", {0, 512, 96}, false);
        check(names(p.kv) == "fp16" && p.kv8 == KvFmt::kAuto, "gemma4, a sliding head of 96: no int8");
        p = kv_plan("gemma4", {0, 64, 64}, false);
        check(names(p.kv) == "fp16 int8 int8k", "gemma4, heads of 64: int8");
        p = kv_plan("gemma4", {0, 128, 32}, false);
        check(names(p.kv) == "fp16", "gemma4, a head of 32: no int8");
        p = kv_plan("inkling2_loop", {8, 80, 0}, false);
        check(names(p.kv) == "fp16" && p.kv8 == KvFmt::kAuto && p.cache_bias, "inkling2_loop, heads of 80: no blocks");
        p = kv_plan("inkling2", {8, 256, 0}, false);
        check(names(p.kv) == "fp16 q8_0 q4_0 k8v4", "inkling2, heads of 256: every block format");
        check(kv_shape_refusal("inkling2_loop", KvFmt::kQ4_0, {8, 80, 0}) ==
                  "--kv q4_0 needs heads of a multiple of 32 values; this model's have 80",
              "words: inkling2 q4_0 heads");
        check(kv_type_refusal("inkling2", KvFmt::kQ8_0, 0.f, true) ==
                  "--kv q8_0 is not built for Metal for Inkling 2; use fp16",
              "words: inkling2 q8_0 on Metal");
    }

    // 3. the words
    {
        check(kv_type_refusal("gemma4", KvFmt::kQ8_0, 0.f, false) ==
                  "--kv q8_0 is supported for qwen35moe, inkling2, nemochonk, kolibri1, flint and lfm2moe models in v1; "
                  "this is a 'gemma4' model",
              "words: q8_0 on gemma4");
        check(kv_type_refusal("qwen35moe", KvFmt::kInt8, 0.f, false) ==
                  "--kv int8 and --kv int8k are Gemma 4's; for a qwen35moe or kolibri1 model use --kv q8_0 (this is a "
                  "'qwen35moe' model)",
              "words: int8 on qwen35moe");
        check(kv_type_refusal("flint", KvFmt::kK8V4, 0.f, false) ==
                  "--kv k8v4 is supported for qwen35moe, inkling2 and nemochonk models; this is a 'flint' model (q8_0 "
                  "halves the cache for kolibri1, flint and lfm2moe, int8 for gemma4)",
              "words: k8v4 on flint");
        check(kv_type_refusal("qwen35moe", KvFmt::kQ4_0, 0.f, true) == "--kv q4_0 is not built for Metal; use q8_0",
              "words: q4_0 on Metal");
        check(kv_type_refusal("gemma4", KvFmt::kFp16, 1.5f, false).empty(),
              "words: cache bias accepted on gemma4");
        check(kv_type_refusal("clover_moe", KvFmt::kQ8_0, 2.f, false).empty(), "clover_moe takes q8_0 and a bias");
        check(kv_type_refusal("deepseek4", KvFmt::kFp16, 0.f, false).empty() &&
                  kv_type_refusal("deepseek4", KvFmt::kAuto, 0.f, true).empty(),
              "fp16 and auto are never refused by type");
        check(kv_shape_refusal("qwen35moe", KvFmt::kQ8_0, {1, 80, 0}) ==
                  "--kv q8_0 needs n_kv*head_dim to be a multiple of 32 (ggml QK8_0); this model has 80",
              "words: qwen35 q8_0 heads");
        check(kv_shape_refusal("qwen35moe", KvFmt::kK8V4, {2, 128, 0}) ==
                  "--kv k8v4 needs heads of 256 values (its rotation's size); this model's have 128; use q8_0",
              "words: qwen35 q4 heads");
        check(kv_shape_refusal("lfm2moe", KvFmt::kQ8_0, {1, 80, 0}) ==
                  "unsupported model: --kv q8_0 needs n_kv * head_dim to be a multiple of 32",
              "words: lfm2moe q8_0 heads");
        check(kv_shape_refusal("gemma4", KvFmt::kInt8K, {0, 512, 96}) ==
                  "unsupported model: --kv int8 needs a head of 64 values or of 128 and up (its readers give a lane a "
                  "dp4a step of four codes); a head of this model is 96 values",
              "words: gemma4 int8 heads");
        check(arch_refusal("/m/x.gguf", "llama") == "/m/x.gguf is a 'llama' model, which this engine does not run",
              "words: no engine");
        // a load meets the type's refusal first, then the no-engine one, then the heads'
        check(kv_refusal("/m/x.gguf", "llama", {}, KvFmt::kQ8_0, 0.f, false).rfind("--kv q8_0 is supported", 0) == 0,
              "order: the type's refusal before the no-engine one");
        check(kv_refusal("/m/x.gguf", "llama", {}, KvFmt::kFp16, 0.f, false) ==
                  "/m/x.gguf is a 'llama' model, which this engine does not run",
              "order: the no-engine refusal");
        check(kv_refusal("/m/x.gguf", "qwen35moe", {2, 128, 0}, KvFmt::kQ4_0, 0.f, false).rfind("--kv q4_0 needs", 0) == 0,
              "order: the heads' refusal last");
    }

    // 4. one rule: listed exactly when nothing refuses it
    {
        const char* archs[] = {"qwen35moe", "clover_moe", "kolibri1", "flint", "lfm2moe", "gemma4", "glm5next",
                               "glm5-next", "deepseek4", "inkling2", "inkling2_loop", "nemochonk"};
        const KvShape shapes[] = {{2, 256, 0}, {2, 128, 0}, {1, 80, 0}, {0, 512, 256}, {0, 512, 96}, {8, 64, 64}, {}};
        int bad = 0;
        for (const char* a : archs)
            for (const KvShape& s : shapes)
                for (bool metal : {false, true}) {
                    const KvPlan p = kv_plan(a, s, metal);
                    for (KvFmt f : kKvNamed) {
                        bool listed = false;
                        for (KvFmt g : p.kv) listed = listed || g == f;
                        if (listed != kv_refusal("/m/x.gguf", a, s, f, 0.f, metal).empty()) ++bad;
                    }
                    if (p.cache_bias != kv_refusal("/m/x.gguf", a, s, KvFmt::kFp16, 1.f, metal).empty()) ++bad;
                    if (p.kv8 != KvFmt::kAuto && !kv_refusal("/m/x.gguf", a, s, p.kv8, 0.f, metal).empty()) ++bad;
                }
        check(bad == 0, "every listed format and bias is one a load takes, and every other is refused");
    }

    // 5. the lines
    {
        const std::vector<std::string> q36 = kv_plan_lines("/m/q36.gguf", "qwen35moe", {2, 256, 0}, KvFmt::kQ8_0, 1.f, false);
        check(q36 == std::vector<std::string>{"plan: model qwen35moe strata-poly", "plan: kv fp16 q8_0 q4_0 k8v4",
                                              "plan: kv8 q8_0", "plan: cache-bias yes", "plan: batch 8"},
              "lines: Qwen3.6 at q8_0 with a bias");
        const std::vector<std::string> g4 = kv_plan_lines("/m/g4.gguf", "gemma4", {0, 512, 256}, KvFmt::kQ8_0, 1.f, false);
        check(g4.size() == 6 && g4[1] == "plan: kv fp16 int8 int8k" && g4[2] == "plan: kv8 int8" &&
                  g4[3] == "plan: cache-bias yes" && g4[4] == "plan: batch 8" &&
                  g4[5] == "plan: refuse --kv q8_0 is supported for qwen35moe, inkling2, nemochonk, kolibri1, flint and "
                           "lfm2moe models in v1; this is a 'gemma4' model",
              "lines: Gemma 4 asked for q8_0 is refused in Engine::open's words");
        const std::vector<std::string> ink =
            kv_plan_lines("/m/ink.gguf", "inkling2_loop", {8, 128, 0}, KvFmt::kK8V4, 1.f, false);
        check(ink == std::vector<std::string>{"plan: model inkling2_loop strata-poly", "plan: kv fp16 q8_0 q4_0 k8v4",
                                              "plan: kv8 q8_0", "plan: cache-bias yes", "plan: draft dflash",
                                              "plan: batch 8"},
              "lines: Inkling 2 at k8v4 with a bias");
        check(kv_plan("inkling2", {8, 128, 0}, false).dflash && !kv_plan("inkling2", {8, 128, 0}, true).dflash &&
                  !kv_plan("qwen35moe", {2, 256, 0}, false).dflash && !kv_plan("gemma4", {0, 512, 256}, false).dflash,
              "draft: Inkling 2 takes a DFlash/DSpark file off Metal, no other type does");
        const std::vector<std::string> glm = kv_plan_lines("/m/glm.gguf", "glm5next", {}, KvFmt::kFp16, 0.f, false);
        check(glm == std::vector<std::string>{"plan: model glm5next strata-poly", "plan: kv fp16", "plan: cache-bias yes",
                                              "plan: batch 8"},
              "lines: no 8-bit cache, no kv8 line");
        const std::vector<std::string> no = kv_plan_lines("/m/l.gguf", "llama", {}, KvFmt::kFp16, 0.f, false);
        check(no.size() == 4 && no[3] == "plan: refuse /m/l.gguf is a 'llama' model, which this engine does not run",
              "lines: a type with no engine is refused, exit 0");
        const std::vector<std::string> nl = kv_plan_lines("/m/a\nb.gguf", "llama", {}, KvFmt::kFp16, 0.f, false);
        check(nl.back().find('\n') == std::string::npos, "lines: a refusal stays on one line");
    }

    std::printf("poly_kv_rules_test: %d checks, %d failed\n", checks, failed);
    return failed == 0 ? 0 : 1;
}
