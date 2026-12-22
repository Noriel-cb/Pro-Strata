// Pro-Strata: pure scheduling policy for vLLM-style concurrent batch slots (--batch N).
//
// Header-only and free of llama.cpp / OS dependencies so frontend/tests/batch_policy_test.cpp
// can pin every decision deterministically on both Windows and Linux.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata_frontend {

// Maximum prefix tokens remembered per idle slot for affinity matching (8 KiB/slot).
inline constexpr size_t kSlotPrefixCap = 2048;

// Cooperative preemption (BYIELD) limits: a long prompt gives way at most twice so it is never starved.
inline constexpr int kMaxYieldsPerRequest = 2;
inline constexpr long long kMinYieldRemainingTokens = 2048;

// Batch-to-solo demotion limits: return to solo MTP path at most twice, and only if enough tokens remain.
inline constexpr int kMaxDemotesPerRequest = 2;
inline constexpr long long kMinDemoteRemainingTokens = 32;

inline size_t common_prefix_len(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

struct SlotAffinityInfo {
    bool idle = false;
    const std::vector<int32_t> * cached_prefix = nullptr;
    uint64_t last_used_seq = 0;   // 0 = never used (empty)
};

// Choose the best idle batch slot for an incoming prompt of `prompt_ids`:
//   1. If any idle slot shares a non-empty prefix (> 0 tokens) with `prompt_ids`, pick the longest match
//      (tie-break by most recently used so warm KV stays hot).
//   2. Otherwise pick an empty (never-used) idle slot, lowest index first.
//   3. Otherwise pick the least-recently-used (LRU) idle slot so other warm conversations stay cached.
// Returns -1 when no slot is idle.
inline int pick_batch_slot(const std::vector<SlotAffinityInfo> & slots, const std::vector<int32_t> & prompt_ids) {
    int best_match = -1;
    size_t best_len = 0;
    uint64_t best_match_lru = 0;

    int first_empty = -1;
    int lru_slot = -1;
    uint64_t lru_seq = UINT64_MAX;

    for (size_t i = 0; i < slots.size(); ++i) {
        const auto & s = slots[i];
        if (!s.idle) {
            continue;
        }
        if (s.cached_prefix != nullptr && !s.cached_prefix->empty() && !prompt_ids.empty()) {
            const size_t len = common_prefix_len(*s.cached_prefix, prompt_ids);
            if (len > best_len || (len > 0 && len == best_len && s.last_used_seq > best_match_lru)) {
                best_len = len;
                best_match = (int) i;
                best_match_lru = s.last_used_seq;
            }
        }
        if (s.last_used_seq == 0) {
            if (first_empty < 0) {
                first_empty = (int) i;
            }
        } else if (s.last_used_seq < lru_seq) {
            lru_seq = s.last_used_seq;
            lru_slot = (int) i;
        }
    }

    if (best_match >= 0) {
        return best_match;
    }
    if (first_empty >= 0) {
        return first_empty;
    }
    return lru_slot;
}

// Whether an admitting prompt read should cooperatives-preempt (BYIELD) for a shorter waiting prompt.
// Mirrors docs/BATCHING.md (#656): waiting prompt must be under half the remaining tokens of the
// current read, with more than kMinYieldRemainingTokens left, text-only, and at most kMaxYieldsPerRequest times.
inline bool should_byield(long long admitting_remaining, long long waiting_prompt_tokens, bool admitting_has_images,
                          bool yield_already_sent, int yields_done, bool has_other_free_slot) {
    if (!has_other_free_slot || admitting_has_images || yield_already_sent) {
        return false;
    }
    if (yields_done >= kMaxYieldsPerRequest) {
        return false;
    }
    if (admitting_remaining <= kMinYieldRemainingTokens || waiting_prompt_tokens <= 0) {
        return false;
    }
    return waiting_prompt_tokens * 2 < admitting_remaining;
}

// Whether the sole remaining decoding batch slot should demote back to the solo GEN path (regaining full MTP).
inline bool should_demote_to_solo(bool allow_solo, bool ctl_busy, bool wait_queue_empty, int decoding_slots,
                                  int other_busy_slots, long long remaining_budget, int demotes_done) {
    if (!allow_solo || ctl_busy || !wait_queue_empty) {
        return false;
    }
    if (decoding_slots != 1 || other_busy_slots != 0) {
        return false;
    }
    if (demotes_done >= kMaxDemotesPerRequest) {
        return false;
    }
    return remaining_budget > kMinDemoteRemainingTokens;
}

}  // namespace strata_frontend
