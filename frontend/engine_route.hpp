// Pro-Strata: one engine for every model the front end is given (the operator, 13 November 2026: "Why can't
// Pro-Strata be one and support 3.6 and 3.8 just like llama.cpp?", then "Make sure it can handle both or any MoE
// models").
//
// Pro-Strata has two engines from two upstreams. strata-poly (PolyStrata) reads a model's GGUF as it is and runs
// qwen35moe, gemma4, deepseek4, lfm2moe, flint, kolibri1 and GLM 5.3 Flash (src/poly/engine.cpp, Engine::open).
// strata (UnbiasedStrata's engine) runs qwen4exp, Qwen3.8-Flash-Next, from a pack made from that GGUF
// (include/strata/artifact/pack.hpp). A program that starts the front end with `--engine .../strata-poly` - PROMPIT
// does, and it gives strata-poly the model, threads, KV and decoding flags after `--` - now gets `strata` for a
// qwen4exp model: the front end reads the model's general.architecture before it starts anything and, for an
// architecture only `strata` runs, starts the `strata` beside the strata-poly it was given, with strata-poly's options
// translated by the table below. Every other architecture goes to strata-poly as before, which refuses one it does
// not run in its own words. `--engine strata` (or any other name) is started as given, as before.
//
// The translation is a table, never a pass-through: `strata` refuses an option it does not know (generate.cpp, "An
// unknown flag is an ERROR"), and two options share a name with a different meaning (--expert-profile: strata-poly's
// is a text file it writes back, strata's a binary one it only reads; --kv: q8_0 against int8). Every option dropped
// or translated is said on stderr, which is the engine log PROMPIT shows.
//
// route_engine() is pure: what it needs from the files and the machine comes in RouteFacts, which main.cpp fills.
// The file helpers below it (the pack's stamp, a profile's shape, a plain profile) use the C++ library only, so
// frontend/tests/route_test.cpp runs them without a model, a GPU or llama.cpp. Names and files go through os_rules.hpp,
// which gives on Linux what this file had before and on Windows its own rule (`\`, drive letters, ".exe").
#pragma once

#include "os_rules.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata_frontend {

// The architectures only `strata` runs. Everything else is strata-poly's to run or refuse.
inline bool strata_only_arch(const std::string & arch) {
    return arch == "qwen4exp";
}

// The attention caches `strata` keeps for a model it runs (src/program/generate.cpp), in the order --plan lists them, each
// with the other name strata-poly's options may give it. The --kv translation below and --plan (strata_plan) both read
// this, so what --plan says strata takes is what a start passes.
struct StrataKv {
    const char * kv;    // strata's own --kv name
    const char * also;  // the other name that means it in strata-poly's options, or nullptr
};
inline constexpr StrataKv kStrataKv[] = {{"fp16", "f16"}, {"int8", "q8_0"}, {"q4_0", "q4"}, {"k8v4", nullptr}};
inline constexpr const char * kStrataKv8 = "int8";   // its 8-bit cache: one scale per 64 values, not q8_0's 32

// strata's --kv for the name strata-poly's options give, or nullptr when strata keeps no such cache.
inline const char * strata_kv(const std::string & val) {
    for (const StrataKv & k : kStrataKv) {
        if (val == k.kv || (k.also != nullptr && val == k.also)) {
            return k.kv;
        }
    }
    return nullptr;
}

struct RouteFacts {
    std::string arch;            // the model's general.architecture
    std::string model;           // the model's GGUF (shard 1 of a split model)
    std::string requested;       // --engine, resolved to a path
    std::string sibling_strata;  // the `strata` beside `requested`, "" when there is none that can be run
    std::string pack_dir;        // where this model's pack is kept (main.cpp makes it before the start)
    std::string profile;         // an expert profile of this model's shape (layers x experts), "" if none
    std::string expert_cache;    // --expert-cache's value for `strata`
    bool mmap_experts = true;    // the experts do not fit in RAM: read them from the GGUF in place
    // (the VRAM reserve and the file tier's reads are strata's own choice since 14 November 2026: its auto-setup
    // reads the GPU's kind and where the experts come from and prints each choice; a --vram-reserve-mib in the
    // options is passed)
    std::string mtp_dir;         // the MTP draft layer's files for `strata --mtp` (main.cpp makes them with strata-mtp
                                 // from --draft-model's GGUF or from an in-file nextn layer), "" when there are none
    std::string mtp_why;         // why --draft-model's file is not used, when it is not
    bool mtp_embedded = false;   // true when mtp_dir came from the main model's own nextn_predict_layers (no --draft-model)
    bool vision = false;         // the front end was given a projector (--mmproj): it will send pictures' rows (GENI)
    bool stream_min_set = false; // STRATA_PREFILL_STREAM_MIN is already in this environment (even empty): the
    std::string stream_min_env;  // operator's, kept; its value
    bool linux_host = false;     // main.cpp: Linux, where strata's unbuffered prompt reads exist (expert_source.cpp,
                                 // open_prompt_direct: "Linux only")
    bool windows_host = false;   // main.cpp: Windows, where strata's file tier reads unbuffered in its RAM-budget mode
                                 // (generate.cpp, set_unbuffered: FILE_FLAG_NO_BUFFERING)
    bool prompt_direct_set = false; // STRATA_PROMPT_DIRECT is already in this environment (even empty): the
    std::string prompt_direct_env;  // operator's, kept; its value
    bool batch_gdn_groups_set = false; // STRATA_BATCH_GDN_GROUPS already set by operator (do not combine with SELF_COMMIT)
};

// The prompt chunk size from which `strata` reads every expert it does not hold, given to it as
// STRATA_PREFILL_STREAM_MIN when its experts come from the disk (route_engine says why); the second where this front end
// also turns on the unbuffered prompt reads (Linux).
inline constexpr int kStreamMinFromDisk = 16384;
inline constexpr int kStreamMinUnbuffered = 5120;

// The RAM budget (GiB) asked of `strata` with the unbuffered prompt reads when its experts come from the disk on Linux,
// and alone on Windows, where it turns on the unbuffered file tier (route_engine says why). strata clamps it to what
// the machine has free and keeps the unbuffered reads either way. A `--resident-budget-gib N` in the options is used in
// its place (0: none), and it is the most such an N may be.
inline constexpr int kPromptDirectBudgetGiB = 2;
inline constexpr double kResidentBudgetMaxGiB = 1024.0;

struct Route {
    std::string error;           // non-empty: start nothing, say this
    bool poly = true;            // the engine started is strata-poly (the front end speaks its dialect)
    bool routed = false;         // strata in place of the strata-poly asked for
    std::string engine;          // the program to start
    std::vector<std::string> args;                            // after `--serve`
    std::vector<std::pair<std::string, std::string>> env;     // set in the engine's environment when not already set
    std::vector<std::string> notes;                           // said on stderr before the start
};

// Whether the token after `flag` is its value. strata-poly's options are `--name` or `--name value` (a number, a
// path, a word); no value starts with "--", so a following "--..." is the next option.
inline bool has_value(const std::vector<std::string> & a, size_t i) {
    return i + 1 < a.size() && a[i + 1].rfind("--", 0) != 0;
}

inline Route route_engine(const RouteFacts & f, const std::vector<std::string> & engine_args) {
    Route r;
    r.engine = f.requested;
    r.args   = engine_args;
    const bool asked_poly = program_name(f.requested) == "strata-poly";
    r.poly = f.requested.find("strata-poly") != std::string::npos;   // the front end's rule before this file
    if (!asked_poly || !strata_only_arch(f.arch)) {
        return r;                                                    // as given
    }
    if (f.sibling_strata.empty()) {
        r.error = f.model + " is a '" + f.arch + "' model, which strata-poly does not run; Pro-Strata runs it with "
                  "`strata`, and there is no `strata` beside " + f.requested + " (put it in " + dir_name(f.requested) + ")";
        return r;
    }
    if (f.pack_dir.empty() || f.profile.empty() || f.expert_cache.empty()) {
        r.error = "internal: the route to strata was asked without its pack, profile or expert cache";
        return r;
    }
    r.poly   = false;
    r.routed = true;
    r.engine = f.sibling_strata;
    r.notes.push_back(f.model + " is a '" + f.arch + "' model: strata-poly does not run it, so " + f.sibling_strata +
                      " does, with strata-poly's options translated");

    std::vector<std::string> out;
    std::string kv = "int8";
    std::string reserve;
    std::string budget_given;   // --resident-budget-gib's value as given, "" when none was
    double budget_gib = 0.0;
    std::string batch_slots;    // --batch / --slots value when > 0
    long batch_slots_n = 0;     // parsed --batch / --slots count
    std::string batch_groups;   // --batch-groups value when given
    bool batch_mtp = false;
    bool kv_given = false, no_drafts = false, no_draft_layer = false;
    std::string draft_model;
    const std::vector<std::string> & a = engine_args;
    for (size_t i = 0; i < a.size(); ++i) {
        const std::string & o = a[i];
        const bool v = has_value(a, i);
        const std::string val = v ? a[i + 1] : std::string();
        if (o == "--max-context" && v) {
            out.push_back(o);
            out.push_back(val);
        } else if (o == "--model" && v) {
            // the GGUF goes to strata as --native (its first shard); the pack comes from it (main.cpp)
        } else if (o == "--threads" && v) {
            r.notes.push_back("--threads " + val + ": not passed; strata picks its own CPU workers (on the Steam Deck "
                              "7 workers wrote 1.30 tok/s against its own 3's 1.58)");
        } else if (o == "--kv" && v) {
            kv_given = true;
            // strata's own four (src/program/generate.cpp): q4_0 and k8v4 rotate what they keep at 4 bits with a
            // 256-point Hadamard transform first (include/strata/kernels/kv_q4.hpp); both measured on Qwen3.8-Flash-Next
            // on the Steam Deck and an RTX 3080, 7 of 7 checks each (15 November 2026, docs/models/qwen38.md)
            const char * named = strata_kv(val);   // kStrataKv, which --plan lists
            if (named == nullptr) {
                r.error = "--kv " + val + ": strata keeps fp16, int8 (q8_0), q4_0 or k8v4 for this model";
                return r;
            }
            kv = named;
            if (val != kv) {
                r.notes.push_back("--kv " + val + " is strata's --kv " + kv);
            }
            if (kv == "q4_0") {
                r.notes.push_back("--kv q4_0: strata keeps keys and values as ggml q4_0 after a 256-point Hadamard "
                                  "rotation");
            } else if (kv == "k8v4") {
                r.notes.push_back("--kv k8v4: strata keeps keys as int8 with one scale per 64 values (not ggml q8_0's "
                                  "32) and values as q4_0 after a 256-point Hadamard rotation");
            }
        } else if (o == "--no-draft" && !v) {
            // strata-poly's --no-draft turns its MTP drafter off and keeps guessing from repeats (--lookup 0 turns
            // those off); strata's the same: no --mtp, repeats kept (said below)
            no_draft_layer = true;
        } else if (o == "--lookup" && v) {
            if (std::atoi(val.c_str()) == 0) {
                no_drafts = true;
            } else {
                r.notes.push_back("--lookup " + val + ": strata guesses from repeats with its own default");
            }
        } else if (o == "--draft-model" && v) {
            draft_model = val;   // Qwen3.8's MTP draft layer (a GGUF of it): main.cpp made f.mtp_dir from it
        } else if (o == "--tail-skip" && v) {
            // the same rule under another name (docs/BACKENDS.md: strata-poly's --tail-skip N leaves out an expert
            // outside VRAM that every token ranks at place N+1 or later; STRATA_ROUTE_TAIL_SKIP=N is strata's)
            r.env.emplace_back("STRATA_ROUTE_TAIL_SKIP", val);
        } else if (o == "--cache-bias" && v) {
            // the same rule under another name (the operator, 16 November 2026: PROMPIT's CACHE BIAS on the ENGINE
            // panel): strata-poly's --cache-bias F adds F to the router score of each expert in VRAM before a token
            // picks, the weights staying the router's (docs/BACKENDS.md); strata's STRATA_ROUTE_PRIOR=F adds it to the
            // logit of each resident expert for the selection and keeps the router's weights (src/kernels/cuda/
            // route_prior.cu), in its verify windows, for routers of 512 experts that pick 10. strata reads it with atof,
            // so the value is checked here: 0 (off) to 16, strata-poly's own range.
            char * end = nullptr;
            const double f = std::strtod(val.c_str(), &end);
            if (val.empty() || end == val.c_str() || *end != '\0' || !(f >= 0.0 && f <= 16.0)) {
                r.error = "--cache-bias " + val + ": a number from 0 (off) to 16";
                return r;
            }
            if (f > 0.0) {
                r.env.emplace_back("STRATA_ROUTE_PRIOR", val);
                r.notes.push_back("--cache-bias " + val + " is strata's STRATA_ROUTE_PRIOR=" + val +
                                  ": an expert already in VRAM is favoured when a token picks its experts; the answers move");
            }
        } else if (o == "--vram-reserve-mib" && v) {
            // the same meaning in both engines: the GPU memory left free beside the expert cache
            reserve = val;
        } else if (o == "--resident-budget-gib" && v) {
            // PROMPIT's RAM CACHE (the operator, 23 November 2026: "shouldn't Prompit have a lever for that for
            // Pro-Strata engine?"): the size of the RAM budget asked for below, in place of kPromptDirectBudgetGiB, where
            // the experts come from the disk; 0 asks for none. strata's own flag, but strata reads it with atof and
            // refuses N <= 0 (src/program/generate.cpp), so the value is checked here: digits and one point, 0 to 1024.
            // strata clamps a budget to the RAM available less 4 GiB and a 0.25 GiB margin (src/core/expert_source.cpp,
            // clamp_resident_budget), so a size too big for the machine keeps less, never more.
            char * end = nullptr;
            const double g = std::strtod(val.c_str(), &end);
            if (val.empty() || val.find_first_not_of("0123456789.") != std::string::npos || end == val.c_str() ||
                *end != '\0' || !(g >= 0.0 && g <= kResidentBudgetMaxGiB)) {
                r.error = "--resident-budget-gib " + val + ": a number of GiB from 0 (no RAM budget) to 1024";
                return r;
            }
            budget_given = val;
            budget_gib = g;
        } else if ((o == "--batch" || o == "--slots") && v) {
            // Concurrent continuous-batching slots (docs/BATCHING.md): same option in both engines.
            // strata accepts 0..32 (clamping to 8 per pipeline group or what fits in VRAM).
            char * end = nullptr;
            const long n = std::strtol(val.c_str(), &end, 10);
            if (val.empty() || val.find_first_not_of("0123456789") != std::string::npos || end == val.c_str() ||
                *end != '\0' || n < 0 || n > 32) {
                r.error = o + " " + val + ": a whole number of batch slots from 0 (off) to 32";
                return r;
            }
            batch_slots = n > 0 ? std::to_string(n) : std::string();
            batch_slots_n = n;
        } else if (o == "--batch-mtp" && !v) {
            batch_mtp = true;
        } else if (o == "--batch-groups" && v) {
            if (val == "auto") {
                batch_groups = val;
            } else {
                char * end = nullptr;
                const long g = std::strtol(val.c_str(), &end, 10);
                if (val.empty() || val.find_first_not_of("0123456789") != std::string::npos || end == val.c_str() ||
                    *end != '\0' || g < 1 || g > 16) {
                    r.error = "--batch-groups " + val + ": 'auto' or a whole number from 1 to 16";
                    return r;
                }
                batch_groups = std::to_string(g);
            }
        } else if (o == "--expert-profile" && v) {
            r.notes.push_back("--expert-profile " + val + ": strata-poly's, not passed (strata reads a binary profile "
                              "of this model's shape: " + f.profile + ")");
        } else {
            r.notes.push_back(o + (v ? " " + val : std::string()) + ": strata-poly's option, not passed to strata");
        }
        if (v) {
            ++i;
        }
    }
    if (!kv_given) {
        r.notes.push_back("--kv: strata keeps an int8 cache (every Steam Deck measurement of this model ran with it)");
    }
    // the verify window: 2 (one guess a step) without the MTP draft layer, as every measurement without it ran; with it,
    // 3 while the layer is sure enough (--spec-min-p 0.5, upstream setup's value): 2-8% faster per question on the Steam
    // Deck and 3-15% on an RTX 3080 than 2, every draft still checked by the model; 4 was a wash on both (its third
    // guess was right 58% of the time) (14 November 2026, docs/models/qwen38.md)
    const bool mtp_on = (!draft_model.empty() || f.mtp_embedded) && !no_draft_layer && !f.mtp_dir.empty();
    out.insert(out.end(), {"--pack", f.pack_dir, "--native", f.model, "--kv", kv, "--spec", mtp_on ? "3" : "2",
                           "--prefill", "auto", "--expert-profile", f.profile, "--expert-cache", f.expert_cache});
    if (!reserve.empty()) {
        out.insert(out.end(), {"--vram-reserve-mib", reserve});
    }
    if (!batch_slots.empty()) {
        out.insert(out.end(), {"--batch", batch_slots});
        if (batch_mtp) {
            out.push_back("--batch-mtp");
        }
        if (!batch_groups.empty()) {
            out.insert(out.end(), {"--batch-groups", batch_groups});
        }
        // Verified zero-loss, exact-arithmetic batch optimizations for `strata` (--batch N, N >= 2):
        //   - STRATA_SLOT_COPY_DIRECT=1 + STRATA_SLOT_COPY_BATCHSYNC=1: direct device-to-device slot copies on
        //     admission/demotion (single sync per device) instead of host-RAM round-trip (~60-88 ms -> ~0.6-2.6 ms).
        //   - STRATA_SLOT_CKPT_MOVE=1 + STRATA_CKPT_POOL=1: move turn checkpoints into slots and reuse dropped
        //     checkpoint storage without ~112 MB host reallocation/zero-fill.
        //   - STRATA_BATCH_ATTN_ROWS=1: fuse QSA block scores, top-k, and decode attention across batch rows into
        //     one launch per step (exact same arithmetic; auto-falls back on kv_mode==1 / gfx103x / gfx906).
        //   - STRATA_BATCH_SELF_COMMIT=1: skip the separate commit graph on 1-row-per-slot windows (~1.1-2.1 ms ->
        //     0.02 ms/window; automatic no-op when --batch-mtp runs multi-row groups; omitted if operator exported
        //     STRATA_BATCH_GDN_GROUPS to avoid verify.cpp's commit=false interaction).
        // All entries use non-overwriting env precedence (setenv(..., 0)), so any operator-set override wins.
        if (batch_slots_n >= 2) {
            r.env.emplace_back("STRATA_SLOT_COPY_DIRECT", "1");
            r.env.emplace_back("STRATA_SLOT_COPY_BATCHSYNC", "1");
            r.env.emplace_back("STRATA_SLOT_CKPT_MOVE", "1");
            r.env.emplace_back("STRATA_CKPT_POOL", "1");
            r.env.emplace_back("STRATA_BATCH_ATTN_ROWS", "1");
            if (!f.batch_gdn_groups_set) {
                r.env.emplace_back("STRATA_BATCH_SELF_COMMIT", "1");
            }
            r.notes.push_back("--batch " + batch_slots + ": enabled exact zero-loss batch optimizations "
                              "(direct device slot copies, checkpoint pooling/move, fused QSA batch rows" +
                              (f.batch_gdn_groups_set ? std::string() : ", one-row self-commit") +
                              "; set any STRATA_* env var to override)");
        }
    } else {
        if (batch_mtp) {
            r.notes.push_back("--batch-mtp: ignored without --batch N (N >= 2)");
        }
        if (!batch_groups.empty()) {
            r.notes.push_back("--batch-groups " + batch_groups + ": ignored without --batch N (N >= 2)");
        }
    }
    if (f.mmap_experts) {
        out.push_back("--mmap-experts");
    }
    // the prompt's expert reads (the operator, 16 November 2026: "It took almost 5 minutes before the first decode"):
    // for a prompt chunk of 1,024 tokens or more `strata` reads EVERY expert it does not hold (src/prefill/prefill.cpp,
    // kStreamAllMinDefault), the faster way where the model sits in RAM (measured on an RTX 5070). Where the experts
    // come from the disk (mmap_experts: they do not fit in RAM), reading only the experts the chunk's tokens route to
    // read fewer bytes and ended sooner on every cold prompt measured, with the same answers (17 November 2026,
    // Flash-Next UD-IQ3_XXS): Ubuntu VM (RTX 3080, 11 GB RAM) 3K / 4K / 7K / 13K tokens 27 / 29 / 32 / 38% faster, the
    // Steam Deck 4K 15%; six long-document questions answered word for word the same on both. Chunks of 16,384 tokens or
    // more keep the old path, since none that long was measured. A value already in the environment is the operator's.
    // With the unbuffered prompt reads below (Linux, this front end's own STRATA_PROMPT_DIRECT=1) the crossover moved
    // (22 November 2026, WSL, RTX 3080, Flash-Next UD-IQ3_XXS, cold, two runs each way, PROMPIT archive/a3): streaming
    // every expert against the routed reads took 1.20 / 1.06 / 1.02 of the time at 2.1K / 3.2K / 3.9K tokens and
    // 0.945 / 0.881 / 0.914 / 0.931 at 6.0K / 8.2K / 12.3K / 16.9K, the answers moving no more than two routed runs
    // moved from each other; so chunks from 5,120 tokens stream there. Windows showed no gain with its buffered reads,
    // and its unbuffered file tier (below) is not measured against this, so it keeps 16,384; the Steam Deck's chunks are
    // 1,024 tokens, under either. A STRATA_PROMPT_DIRECT the operator set keeps 16,384 too: the read mode is then
    // theirs, and the buffered measurements above are what holds for it. So does a RAM budget of 0 given in the options
    // (PROMPIT's RAM CACHE off): no budget, no unbuffered reads.
    const bool budget_set = !budget_given.empty();
    const bool budget_off = budget_set && !(budget_gib > 0.0);
    const std::string budget = budget_set ? budget_given : std::to_string(kPromptDirectBudgetGiB);
    const std::string as_given = budget_set ? ", as given" : "";
    const bool unbuffered_by_us = f.linux_host && !f.prompt_direct_set && !budget_off;
    const bool unbuffered_win = f.windows_host && !f.prompt_direct_set && !budget_off;
    const int stream_min = unbuffered_by_us ? kStreamMinUnbuffered : kStreamMinFromDisk;
    if (f.mmap_experts) {
        if (!f.stream_min_set) {
            r.env.emplace_back("STRATA_PREFILL_STREAM_MIN", std::to_string(stream_min));
            if (unbuffered_by_us || unbuffered_win) {
                // Tell strata this threshold is the frontend's default for non-fused GPUs so GPUs with fused int8
                // prompt kernels can still stream from 1024 tokens; an operator-set STRATA_PREFILL_STREAM_MIN omits this.
                r.env.emplace_back("STRATA_PREFILL_STREAM_MIN_AUTO", "1");
            }
            r.notes.push_back("the experts are read from the disk, so a prompt chunk under " +
                              std::to_string(stream_min) + " tokens reads only the experts its tokens use "
                              "(STRATA_PREFILL_STREAM_MIN=" + std::to_string(stream_min) +
                              "; set it to choose otherwise)");
        } else {
            r.notes.push_back("STRATA_PREFILL_STREAM_MIN=" + f.stream_min_env + ": as set (kept in place of " +
                              std::to_string(stream_min) + " for experts read from the disk)");
        }
        // the prompt's expert reads unbuffered (the operator, 21 November 2026: "a consistent 500 tok/s"): strata's
        // STRATA_PROMPT_DIRECT=1 reads the prompt path's experts with O_DIRECT while decoding keeps the file cache,
        // and strata honours it only in its RAM-budget mode (generate.cpp, after the RAM copy is built), so a small
        // budget is asked with it. Measured on Flash-Next UD-IQ3_XXS from a cold file cache, the same requests each
        // way (PROMPIT archive/prefill-ab, findings 2e-2f):
        //   - WSL, RTX 3080, 13 GB: 1.3K / 4.3K / 8.3K tokens 123-126 / 266-272 / 339-346 tok/s ->
        //     166-168 / 398-423 / 520-524. The unbuffered reads are most of it: the budget mode alone (0.01 GiB) read as
        //     before. Decoding over 1,000 tokens 48 -> 53 tok/s. The first ~100 tokens after a short prompt decode
        //     slower (25-32 against 33-45: the prompt no longer warms the file cache), caught up by ~600.
        //   - Steam Deck, 14.8 GB shared: strata clamped the budget to 0 (it keeps 4 GiB of headroom) and read every
        //     expert unbuffered: 1.3K / 4.4K tokens 16-18 / 20-22 -> 21-22 / 28-29 tok/s, decoding the same.
        //   - The answers moved no more than two runs of the old way moved from each other.
        // Linux only: strata has no unbuffered prompt reads elsewhere. A STRATA_PROMPT_DIRECT already in the environment
        // (even empty) is the operator's: kept, and then no budget is asked for either, unless the options give one.
        // A size given in the options (--resident-budget-gib N, PROMPIT's RAM CACHE) is asked for in place of
        // kPromptDirectBudgetGiB; 0 asks for none and leaves the reads to the file cache. Measured at 1.3K / 8.2K tokens
        // (WSL, RTX 3080, Flash-Next UD-IQ3_XXS, PROMPIT archive/prefill-ab/size-wsl-out.txt): 2 GiB 154 / 538-571 tok/s,
        // 4 GiB 185-195 / 527-532, 6 GiB 205-209 / 547-572; decoding after the 8.2K prompt 51-57 tok/s at 2 against
        // 43-49 at 4 and 6.
        if (f.linux_host) {
            if (budget_off) {
                r.notes.push_back("--resident-budget-gib " + budget_given + ": no RAM budget is asked for, so the experts "
                                  "the GPU does not hold are read from the disk through the file cache");
            } else if (!f.prompt_direct_set) {
                out.insert(out.end(), {"--resident-budget-gib", budget});
                r.env.emplace_back("STRATA_PROMPT_DIRECT", "1");
                r.notes.push_back("the experts are read from the disk, so the prompt's expert reads go unbuffered and up "
                                  "to " + budget + " GiB of the most used experts stay in "
                                  "RAM (--resident-budget-gib " + budget + as_given +
                                  ", STRATA_PROMPT_DIRECT=1; strata keeps less, or none, where memory is short; set "
                                  "STRATA_PROMPT_DIRECT to choose otherwise)");
            } else if (budget_set) {
                out.insert(out.end(), {"--resident-budget-gib", budget});
                r.notes.push_back("STRATA_PROMPT_DIRECT=" + f.prompt_direct_env + ": as set; up to " + budget + " GiB of "
                                  "the most used experts stay in RAM (--resident-budget-gib " + budget + as_given +
                                  "; strata keeps less, or none, where memory is short)");
            } else {
                r.notes.push_back("STRATA_PROMPT_DIRECT=" + f.prompt_direct_env + ": as set (no RAM budget is asked for "
                                  "in its place)");
            }
        } else if (f.windows_host) {
            // Windows has no unbuffered prompt reads, but the RAM budget alone turns on strata's unbuffered FILE TIER
            // there (generate.cpp #286: FILE_FLAG_NO_BUFFERING and overlapped reads in place of the mapping's page
            // faults), and only when the file cache could not keep the experts anyway (#577 decides again once the RAM
            // copy is built, so a PC with the RAM for them keeps the file cache). Measured on Flash-Next UD-IQ3_XXS,
            // RTX 3080, 32 GB, the same requests each way, mirrored (PROMPIT archive/a3, findings 2j-2k, 22 November
            // 2026): prompts of 1.3K / 4.4K / 8.3K tokens 99-111 / 224-231 / 291-357 tok/s -> 165-168 / 436-440 /
            // 551-554 at 2 GiB (4 GiB: 2-10% more); decoding 600-token replies 51-62 -> 58-72 tok/s; the start 30 s ->
            // 12-15 s; twelve questions about the manual right 48 of 48 at 4 GiB, and 48 of 48 through this front end
            // at 2 GiB against the old way (prompts 226-237 -> 397-402 tok/s on average, decoding 57-59 -> 69-70), the
            // answers moving from the old way's about as much as the old way moved from itself. The operator's STRATA_PROMPT_DIRECT (even
            // empty), which strata does not read on Windows, says the read mode is theirs here too: no budget then,
            // unless the options give one. A size given there is asked for in place of kPromptDirectBudgetGiB (4 GiB
            // above: 1.3K tokens 178-181 tok/s against 2 GiB's 165-168); 0 asks for none.
            if (budget_off) {
                r.notes.push_back("--resident-budget-gib " + budget_given + ": no RAM budget is asked for, so the experts "
                                  "the GPU does not hold are read from the disk through the file cache");
            } else if (!f.prompt_direct_set || budget_set) {
                out.insert(out.end(), {"--resident-budget-gib", budget});
                r.notes.push_back((f.prompt_direct_set ? "STRATA_PROMPT_DIRECT=" + f.prompt_direct_env + ": as set; " :
                                                         std::string()) +
                                  "the experts are read from the disk, so strata reads them unbuffered and up to " +
                                  budget + " GiB of the most used stay in RAM "
                                  "(--resident-budget-gib " + budget + as_given +
                                  "; strata keeps less, or none, where memory is short, and the file cache where RAM "
                                  "can keep the experts" +
                                  (f.prompt_direct_set ? std::string(")") : "; set STRATA_PROMPT_DIRECT to choose otherwise)"));
            } else {
                r.notes.push_back("STRATA_PROMPT_DIRECT=" + f.prompt_direct_env + ": as set (no RAM budget is asked for "
                                  "in its place)");
            }
        } else if (budget_set) {
            r.notes.push_back("--resident-budget-gib " + budget_given + ": not passed (this front end asks strata for a "
                              "RAM budget on Linux and Windows only)");
        }
    } else if (budget_set) {
        r.notes.push_back("--resident-budget-gib " + budget_given + ": not passed, since the experts fit in RAM, where the "
                          "file cache keeps them");
    }
    // pictures (the operator, 16 November 2026: Flash-Next with its projector said "started without --vision" on every
    // request that carried one): the front end encodes them and hands the rows over as GENI, which `strata` refuses
    // unless it was started with --vision (src/program/generate.cpp). strata-poly has no such switch, so nothing in
    // its options asks for it; the projector given to the front end is the ask. It costs `strata` one table of
    // (max-context + 64) x 3 int32 on the card.
    if (f.vision) {
        out.push_back("--vision");
        r.notes.push_back("--mmproj: strata is started with --vision, so it takes the pictures' rows the front end encodes");
    }
    if (no_drafts) {
        out.insert(out.end(), {"--suffix-draft", "0"});
    }
    // the MTP draft layer: only from a file the options name (--draft-model), never one found by itself, and off with
    // --no-draft as in strata-poly. --mtp-hnorm stream: the draft layer's hidden-input norm one stream at a time,
    // as llama.cpp's MTP graph does, which accepted more drafts than strata's pooled default on every prompt tried
    // with a layer made from a GGUF (Steam Deck, 13 November 2026, docs/models/qwen38.md)
    if (draft_model.empty()) {
        if (no_draft_layer) {
            r.notes.push_back("--no-draft: strata runs no MTP draft layer here; it still guesses from repeats");
        } else if (mtp_on) {
            out.insert(out.end(), {"--mtp", f.mtp_dir, "--mtp-hnorm", "stream", "--spec-min-p", "0.5"});
            r.notes.push_back("the model's own MTP layer: strata's MTP draft layer, from the files strata-mtp made in " +
                              f.mtp_dir);
        } else if (!f.mtp_why.empty()) {
            r.notes.push_back("the model's own MTP layer: not used (" + f.mtp_why + "); it guesses from repeats only");
        }
    } else if (no_draft_layer) {
        r.notes.push_back("--draft-model " + draft_model + ": not used, since --no-draft turns the MTP draft layer "
                          "off; it guesses from repeats only");
    } else if (mtp_on) {
        out.insert(out.end(), {"--mtp", f.mtp_dir, "--mtp-hnorm", "stream", "--spec-min-p", "0.5"});
        r.notes.push_back("--draft-model " + draft_model + ": strata's MTP draft layer, from the files strata-mtp made "
                          "in " + f.mtp_dir + " (about 840 MiB of GPU memory, which comes out of the expert cache)");
    } else {
        r.notes.push_back("--draft-model " + draft_model + ": not used (" +
                          (f.mtp_why.empty() ? std::string("no draft layer was made from it") : f.mtp_why) +
                          "); it guesses from repeats only");
    }
    r.args = out;
    return r;
}

// --plan for a model the front end hands to `strata` (main.cpp asks strata-poly's own --plan for the others): the
// contract's lines (strata-poly's src/poly/kv_rules.hpp, kv_plan_lines), the caches being kStrataKv and the refusal
// route_engine's own on the same options. Nothing is made: the pack, profile and expert cache are named only so that
// route_engine reads the options as it would at a start.
inline std::vector<std::string> strata_plan(RouteFacts f, const std::vector<std::string> & engine_args) {
    f.pack_dir = f.profile = f.expert_cache = "(--plan: not made)";
    const Route r = route_engine(f, engine_args);
    std::string kv = "plan: kv";
    for (const StrataKv & k : kStrataKv) {
        kv += std::string(" ") + k.kv;
    }
    std::vector<std::string> out = {"plan: model " + f.arch + " strata", kv, std::string("plan: kv8 ") + kStrataKv8,
                                    "plan: cache-bias yes", "plan: batch 8", "plan: batch-mtp yes"};
    std::string why = r.error;
    for (char & c : why) {
        if (c == '\n' || c == '\r') {
            c = ' ';
        }
    }
    if (!why.empty()) {
        out.push_back("plan: refuse " + why);
    }
    return out;
}

// ---- files: the pack's stamp, a profile's shape, a plain profile ---------------------------------------------------

// The stamp says which files a pack was made from: a pack whose stamp does not match the model's shards now is made
// again, since its native_experts.txt holds offsets into those files.
struct ShardStamp {
    std::string name;
    uint64_t size = 0;
    int64_t mtime_ns = 0;
};

inline std::string stamp_text(const std::vector<ShardStamp> & shards) {
    std::string s = "pro-strata pack source v1\n";
    for (const ShardStamp & x : shards) {
        s += "shard " + x.name + " " + std::to_string(x.size) + " " + std::to_string(x.mtime_ns) + "\n";
    }
    return s;
}

inline bool read_file(const std::string & path, std::string & out) {
    std::FILE * f = open_file(path, "rb");
    if (f == nullptr) {
        return false;
    }
    out.clear();
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        out.append(buf, n);
    }
    std::fclose(f);
    return true;
}

// Written beside, then renamed: a reader never sees half a file.
inline bool write_file_atomic(const std::string & path, const std::string & data, std::string & err) {
    const std::string tmp = path + ".tmp";
    std::FILE * f = open_file(tmp, "wb");
    if (f == nullptr) {
        err = "cannot create " + tmp;
        return false;
    }
    const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    if (std::fclose(f) != 0 || !ok) {
        remove_file(tmp);
        err = "cannot write " + tmp;
        return false;
    }
    if (!replace_file(tmp, path)) {
        remove_file(tmp);
        err = "cannot rename " + tmp;
        return false;
    }
    return true;
}

// A pack is ready when its last file is in place (strata-pack renames native_experts.txt last) and its stamp is
// this model's.
inline bool pack_ready(const std::string & dir, const std::vector<ShardStamp> & shards) {
    std::string have, last;
    return read_file(dir + "/pack-source.txt", have) && have == stamp_text(shards) &&
           read_file(dir + "/native_experts.txt", last) && !last.empty();
}

// The same for the MTP draft layer's files (strata-mtp renames dense.txt last; the stamp is the draft GGUF's).
inline bool mtp_ready(const std::string & dir, const std::vector<ShardStamp> & file) {
    std::string have, last;
    return read_file(dir + "/mtp-source.txt", have) && have == stamp_text(file) &&
           read_file(dir + "/dense.txt", last) && !last.empty();
}

// Whether `path` is an expert profile (strata's: "STRP", version 1, layers, experts, slots, ranked) of this shape.
inline bool profile_fits(const std::string & path, uint32_t n_layers, uint32_t n_expert) {
    std::FILE * f = open_file(path, "rb");
    if (f == nullptr) {
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    const bool ok = std::fread(magic, 1, 4, f) == 4 && std::fread(hdr, 4, 5, f) == 5;
    std::fclose(f);
    return ok && std::memcmp(magic, "STRP", 4) == 0 && hdr[0] == 1 && hdr[1] == n_layers && hdr[2] == n_expert &&
           hdr[4] <= hdr[3];
}

// A profile with no knowledge in it, for a model none is shipped for: every (layer, expert) ranked, the layers taking
// turns (rank r is layer r % L, expert r / L), so a cache of any size holds the same share of every layer. The adaptive
// tier then moves in what the model really uses. strata's format (src/core/expert_cache.cpp, write_expert_profile):
// "STRP", 1, L, E, L*E, L*E (uint32), the pairs (uint16 layer, uint16 expert), then the L x E int32 table of ranks.
inline bool write_plain_profile(const std::string & path, uint32_t n_layers, uint32_t n_expert, std::string & err) {
    if (n_layers == 0 || n_expert == 0 || n_layers > 65535 || n_expert > 65535) {
        err = "the model's layout does not fit a profile";
        return false;
    }
    const uint32_t n = n_layers * n_expert;
    std::string d = "STRP";
    const uint32_t hdr[5] = {1u, n_layers, n_expert, n, n};
    d.append(reinterpret_cast<const char *>(hdr), sizeof hdr);
    std::vector<int32_t> table((size_t) n, -1);
    for (uint32_t r = 0; r < n; ++r) {
        const uint16_t l = (uint16_t) (r % n_layers), e = (uint16_t) (r / n_layers);
        d.append(reinterpret_cast<const char *>(&l), 2);
        d.append(reinterpret_cast<const char *>(&e), 2);
        table[(size_t) l * n_expert + e] = (int32_t) r;
    }
    d.append(reinterpret_cast<const char *>(table.data()), table.size() * sizeof(int32_t));
    return write_file_atomic(path, d, err);
}

}  // namespace strata_frontend
