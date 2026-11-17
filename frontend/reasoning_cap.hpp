// Pro-Strata: the thinking cap (a request's reasoning_budget_tokens) for an engine that samples in its own process.
//
// The operator, 17 November 2026: PROMPIT capped Flash-Next's thinking at 17,663 tokens and it thought about 27,300, on a
// 32,768-token window, so a step could think its way to the handoff without answering. llama-server keeps the cap with
// a sampler (common/reasoning-budget.cpp): it counts the tokens after the thinking's start tag and, when they run out,
// forces the budget message and the end tag one token at a time. strata and strata-poly sample inside their own process
// and take no forced token, so the front end keeps the cap itself: it counts the same way, and when the count runs out
// it stops the engine's request and continues it with the forced tokens appended (strata_context.cpp). The engine
// continues from its live session, so nothing is read again but the forced tokens (Ubuntu VM, 17 November 2026: a
// continuation of every token written reused 73 of 76 tokens; one that dropped tokens went back to the turn's start).
//
// This class is the counting only, the rules of llama.cpp's sampler, with no llama.cpp in it, so frontend/tests/
// reasoning_cap_test.cpp runs it without a model:
//   IDLE          until a start sequence is written (the generation prompt counts: a template that opens the thinking
//                 itself starts the count at the first token)
//   COUNTING      each token takes one from the budget; an end sequence ends the thinking (DONE)
//   WAITING_UTF8  the budget is spent in the middle of a character: the tokens that finish it are let through
//   DUE           the budget is spent: the forced tokens are to be written. An end sequence written before they are (the
//                 engine writes a few tokens between the stop and its end) ends the thinking as it is (DONE)
//   DONE          until a new start sequence, which gives a fresh budget (a model that opens a second thinking block)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata_frontend {

class ReasoningCap {
public:
    enum State { IDLE, COUNTING, WAITING_UTF8, DUE, DONE };

    ReasoningCap(std::vector<std::vector<int32_t>> starts, std::vector<std::vector<int32_t>> ends,
                 std::vector<int32_t> forced, int32_t budget)
        : starts_(std::move(starts)), ends_(std::move(ends)), forced_(std::move(forced)), budget_(budget) {
        for (const auto & s : starts_) longest_ = std::max(longest_, s.size());
        for (const auto & s : ends_)   longest_ = std::max(longest_, s.size());
    }

    // Usable only with a start, an end and something to force (llama.cpp arms its sampler on the same three).
    bool armed() const { return !starts_.empty() && !ends_.empty() && !forced_.empty() && budget_ >= 0; }

    // A token of the generation prompt or of the reply. utf8_complete: its text does not end inside a character.
    void accept(int32_t tok, bool utf8_complete) {
        recent_.push_back(tok);
        if (recent_.size() > longest_) recent_.erase(recent_.begin());
        switch (state_) {
            case IDLE:
            case DONE:
                if (ends_with_any(starts_)) {
                    state_ = budget_ <= 0 ? DUE : COUNTING;
                    remaining_ = budget_;
                    ++blocks_;
                }
                break;
            case COUNTING:
            case WAITING_UTF8:
                if (ends_with_any(ends_)) {
                    state_ = DONE;
                    break;
                }
                if (state_ == WAITING_UTF8) {
                    if (utf8_complete) state_ = DUE;
                } else if (--remaining_ <= 0) {
                    state_ = utf8_complete ? DUE : WAITING_UTF8;
                }
                break;
            case DUE:
                if (ends_with_any(ends_)) state_ = DONE;   // the model closed it itself before the forced tokens
                break;
        }
    }

    // The forced tokens are to be written now.
    bool due() const { return state_ == DUE; }
    const std::vector<int32_t> & forced() const { return forced_; }

    // The forced tokens went out (they end with the end sequence): the thinking is over until a new start.
    void forced_written() {
        if (state_ == DUE) {
            state_ = DONE;
            recent_.assign(forced_.end() - (std::ptrdiff_t) std::min(forced_.size(), longest_), forced_.end());
            ++forced_n_;
        }
    }

    State   state()     const { return state_; }
    int32_t remaining() const { return remaining_; }
    int32_t budget()    const { return budget_; }
    int     blocks()    const { return blocks_; }      // thinking blocks opened
    int     forced_n()  const { return forced_n_; }    // times the forced tokens were written

private:
    bool ends_with_any(const std::vector<std::vector<int32_t>> & seqs) const {
        for (const auto & s : seqs) {
            if (s.empty() || s.size() > recent_.size()) continue;
            if (std::equal(s.begin(), s.end(), recent_.end() - (std::ptrdiff_t) s.size())) return true;
        }
        return false;
    }

    std::vector<std::vector<int32_t>> starts_, ends_;
    std::vector<int32_t> forced_;
    int32_t budget_ = -1;
    size_t  longest_ = 1;
    std::vector<int32_t> recent_;   // the last `longest_` tokens, for the start and end sequences
    State   state_ = IDLE;
    int32_t remaining_ = 0;
    int     blocks_ = 0, forced_n_ = 0;
};

}  // namespace strata_frontend
