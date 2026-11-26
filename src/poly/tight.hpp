// src/poly/tight.hpp - Pro-Strata: tight memory (--tight auto|on|off), 9 November 2026.
//
// A small card beside RAM that cannot hold every expert the card does not: Qwen3.6-35B-A3B UD-Q2_K_XL (9.9 GiB of
// routed experts) on 4 GB of VRAM and 10 GB of RAM ran at 4.7 to 7 tokens/s with every default, and at 36 to 42 with
// four things changed (UPSTREAM.md, "Tight memory", has every run):
//
//   1. no guesses (--window 1): a window's tokens route to more experts than one token, and the draft block takes
//      VRAM from the expert cache.  Off alone: 19 to 32 with the draft gone, 6 to 21 with it.
//   2. no expert swaps while an answer is written (--expert-swaps 0): a swap reads the expert in from the file, and
//      past the file cache that is the disk.  With them on: 3.8 to 14; with 8 of 64: 3.6 to 15.
//   3. a prompt batch of 256 and a staging buffer that borrows nothing from the expert cache (--prompt-batch 256
//      --stage-mib 128): 300 more experts on a 4 GB card, and an answer after a 5,500-token prompt at 30 tokens/s
//      instead of 17, the prompt read about as fast.
//   4. the experts outside VRAM (Options::ram_experts_mib) all mapped when they fit in free RAM with 0.5 GiB to
//      spare, not upstream's 4 (34 to 40 tokens/s at 10 GB, about 0.9 GiB to spare; 22 to 38 at 9.5 GB, about 0.4;
//      at 9 GB, about 0.1 short, 8 to 20); else a budget of what is free less 2 GiB, not 4 (7.4 to 13.4 at 8 GB,
//      twice, where upstream's budget gave 5 to 7.6 and mapping them all 1.5 to 3).  These are two different risks.
//      Mapped experts are file cache, which gives way; a budget is held, and the process runs 1.3 to 1.7 GiB above
//      it.  So a budget of what is free less 1 GiB was killed by systemd-oomd at 8 GB on 10 November.  Less 1.5 GiB
//      survived twice there (9.6 to 18), on 1.2 GiB of swap, as did less 2 GiB on 0.9 to 1.1; on a machine with no
//      cgroup cap the failure is a stalled desktop, not a clean kill, so the wider margin.
//
// Auto turns it on only where it was measured to help: one discrete card (an APU's VRAM is the RAM; a split's cards
// each hold a part), that holds less than half of the routed experts, beside RAM in which the rest do not fit with
// upstream's 4 GiB to spare.  The estimate is made before the load, from the file and the card's free VRAM, and is
// cautious: it counts a 1,024-token batch's scratch, so the stand-in's estimate was 0.4 GiB of experts on the card
// where the load put 1.6.
//
// Pure arithmetic, no CUDA: src/poly/tight_test.cpp checks it on the host.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::poly {

constexpr size_t kTightGiB = size_t(1) << 30;
constexpr size_t kRamHeadroom = 4 * kTightGiB;           // upstream's rule: to spare when mapping, free beside a budget
constexpr size_t kTightMapMargin = kTightGiB / 2;        // tight: to spare in free RAM when every expert is mapped
constexpr size_t kTightBudgetHeadroom = 2 * kTightGiB;   // tight: left free beside a budget
constexpr int kTightPromptBatch = 256;
constexpr int kTightStageMib = 128;

struct TightIn {
    int mode = -1;             // --tight: -1 auto, 0 off, 1 on
    bool split = false;        // the layers are split over several cards
    bool integrated = false;   // the GPU's memory is the machine's RAM
    size_t card_free = 0;      // VRAM free before the load
    size_t reserve = 0;        // VRAM left free beside the expert cache
    size_t experts = 0;        // the routed experts' bytes in the file
    size_t other = 0;          // the other weights the card holds
    size_t rows = 0;           // the attention caches and a prompt batch's scratch, as estimated
    size_t ram = 0;            // RAM available now (0: not known)
};

struct TightPlan {
    bool on = false;
    std::string why;           // one clause, for the load's message
};

inline std::string tight_gib(size_t b) {
    char s[32];
    std::snprintf(s, sizeof(s), "%.1f GiB", (double) b / (double) kTightGiB);
    return s;
}

inline TightPlan plan_tight(const TightIn& in) {
    if (in.mode == 0) return {false, "--tight off"};
    if (in.mode == 1) return {true, "--tight on"};
    if (in.split) return {false, "the layers are split over several cards"};
    if (in.integrated) return {false, "the GPU shares the machine's RAM"};
    if (in.ram == 0 || in.experts == 0) return {false, "the RAM or the experts' size is not known"};
    const size_t used = in.reserve + in.other + in.rows;
    const size_t room = in.card_free > used ? in.card_free - used : 0;
    const size_t on_card = std::min(room, in.experts), outside = in.experts - on_card;
    if (on_card >= in.experts - in.experts / 2) return {false, "half or more of the experts fit in VRAM"};
    if (outside + kRamHeadroom <= in.ram) return {false, "the experts outside VRAM fit in RAM"};
    // estimates, so the clause names no sizes the load's own lines would contradict; only the RAM is measured
    return {true, "under half of the " + tight_gib(in.experts) + " of experts fit in VRAM, and RAM, " +
                      tight_gib(in.ram) + " free, cannot hold the rest with 4 GiB to spare"};
}

// Options::ram_experts_mib when it was not asked for: -1 maps every expert outside VRAM, which the file cache then
// holds; else a budget in MiB of RAM this process holds for the ones used most.  Upstream's rule with kRamHeadroom
// for both; under tight memory kTightMapMargin to map them all, kTightBudgetHeadroom beside a budget.  `avail` 0
// (not known) or locked experts: all of them.
inline int64_t ram_budget_mib(size_t outside, size_t avail, bool tight, bool lock) {
    const size_t margin = tight ? kTightMapMargin : kRamHeadroom;
    const size_t headroom = tight ? kTightBudgetHeadroom : kRamHeadroom;
    if (!avail || lock || outside + margin <= avail) return -1;
    return std::max<int64_t>(1024, (int64_t) ((avail > headroom ? avail - headroom : 0) >> 20));
}

// Pro-Strata (Phase 1 convergence): parse PROMPIT's --resident-budget-gib value using the same rule as
// frontend/engine_route.hpp (digits and at most one '.', 0 to 1024 GiB; 0 disables RAM budget & auto direct reads).
inline constexpr double kResidentBudgetMaxGiB = 1024.0;
inline bool parse_resident_budget_gib(const std::string& val, double& out, std::string& err) {
    if (val.empty() || val.find_first_not_of("0123456789.") != std::string::npos) {
        err = "--resident-budget-gib " + val + ": a number of GiB from 0 (no RAM budget) to 1024";
        return false;
    }
    char* end = nullptr;
    const double g = std::strtod(val.c_str(), &end);
    if (end == val.c_str() || *end != '\0' || !(g >= 0.0 && g <= kResidentBudgetMaxGiB)) {
        err = "--resident-budget-gib " + val + ": a number of GiB from 0 (no RAM budget) to 1024";
        return false;
    }
    out = g;
    err.clear();
    return true;
}

// Clamp an explicit --resident-budget-gib (> 0) to available RAM less headroom and a 256 MiB margin (matching strata's
// clamp_resident_budget in src/core/expert_source.cpp:89-95). Returns 0 when available RAM is at or below headroom
// (e.g. Steam Deck shared memory), so strata-poly skips pool_ allocation while still keeping unbuffered prompt reads.
inline int64_t clamp_resident_budget_mib(double gib, size_t avail, bool tight) {
    if (!(gib > 0.0)) return -1;
    const uint64_t req = (uint64_t) (gib * (double) kTightGiB);
    if (avail == 0) return std::max<int64_t>(1, (int64_t) (req >> 20));
    const uint64_t headroom = tight ? kTightBudgetHeadroom : kRamHeadroom;
    const uint64_t room = avail > headroom ? avail - headroom : 0;
    if (req <= room) return std::max<int64_t>(1, (int64_t) (req >> 20));
    const uint64_t margin = 256ull << 20;
    const uint64_t clamped = room > margin ? room - margin : 0;
    return (int64_t) (clamped >> 20);
}

}  // namespace strata::poly
