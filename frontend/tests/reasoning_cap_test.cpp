// Pro-Strata: frontend/reasoning_cap.hpp, the thinking cap's count (llama.cpp's reasoning-budget rules). No model, no
// GPU, no llama.cpp.
//
//   c++ -std=c++20 -I frontend frontend/tests/reasoning_cap_test.cpp -o reasoning_cap_test && ./reasoning_cap_test
//
// Cases:
//   1. a template that opens the thinking itself: the count starts at the first token; due after the budget; DONE after
//      the forced tokens
//   2. the model closes the thinking first: never due
//   3. a budget of 0: due at the start tag
//   4. the budget spent inside a character: the tokens that finish it go through first
//   5. due, then the engine writes the end tag itself before the forced tokens: DONE, nothing forced
//   6. a second thinking block: a fresh budget
//   7. an end sequence of two tokens, matched across them; a start sequence of two tokens
//   8. not armed without something to force, without an end, or with the cap off (-1)
//   9. no start tag ever: nothing counts
#include "reasoning_cap.hpp"

#include <cstdio>
#include <vector>

using namespace strata_frontend;

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

// token ids of a pretend vocabulary: 1 <|im_start|>, 2 assistant, 3 \n, 7 <think>, 8 </think>, 9 the budget message,
// 20.. words; 99 a token that ends inside a character
enum : int32_t { IM = 1, ASSIST = 2, NL = 3, THINK = 7, UNTHINK = 8, MSG = 9, W = 20, HALF = 99 };

static ReasoningCap cap(int32_t budget) {
    return ReasoningCap({{THINK}}, {{UNTHINK}}, {MSG, UNTHINK}, budget);
}
static void prime(ReasoningCap & c) {   // "<|im_start|>assistant\n<think>\n": the generation prompt
    for (int32_t t : {IM, ASSIST, NL, THINK, NL}) c.accept(t, true);
}

int main() {
    // 1.
    {
        ReasoningCap c = cap(5);
        CHECK(c.armed() && c.state() == ReasoningCap::IDLE);
        prime(c);
        CHECK(c.state() == ReasoningCap::COUNTING && c.remaining() == 4);   // the "\n" after <think> is the first counted
        for (int i = 0; i < 3; ++i) c.accept(W + i, true);
        CHECK(c.state() == ReasoningCap::COUNTING && !c.due() && c.remaining() == 1);
        c.accept(W + 3, true);
        CHECK(c.due() && c.remaining() == 0);
        c.forced_written();
        CHECK(c.state() == ReasoningCap::DONE && c.forced_n() == 1 && !c.due());
        c.accept(W, true);
        CHECK(c.state() == ReasoningCap::DONE);
    }
    // 2.
    {
        ReasoningCap c = cap(100);
        prime(c);
        for (int i = 0; i < 10; ++i) c.accept(W + i, true);
        c.accept(UNTHINK, true);
        CHECK(c.state() == ReasoningCap::DONE);
        for (int i = 0; i < 200; ++i) c.accept(W, true);
        CHECK(c.state() == ReasoningCap::DONE && !c.due() && c.forced_n() == 0);
    }
    // 3.
    {
        ReasoningCap c = cap(0);
        for (int32_t t : {IM, ASSIST, NL}) c.accept(t, true);
        CHECK(c.state() == ReasoningCap::IDLE);
        c.accept(THINK, true);
        CHECK(c.due());
    }
    // 4.
    {
        ReasoningCap c = cap(2);
        prime(c);                       // 1 left
        c.accept(HALF, false);          // spent inside a character
        CHECK(c.state() == ReasoningCap::WAITING_UTF8 && !c.due());
        c.accept(HALF, false);
        CHECK(c.state() == ReasoningCap::WAITING_UTF8);
        c.accept(W, true);
        CHECK(c.due());
    }
    // 5.
    {
        ReasoningCap c = cap(3);
        prime(c);
        c.accept(W, true);
        c.accept(W, true);
        CHECK(c.due());
        c.accept(W, true);              // the engine's tokens between the stop and its end
        CHECK(c.due());
        c.accept(UNTHINK, true);
        CHECK(c.state() == ReasoningCap::DONE && c.forced_n() == 0);
    }
    // 6.
    {
        ReasoningCap c = cap(3);
        prime(c);
        c.accept(W, true);
        c.accept(UNTHINK, true);
        CHECK(c.state() == ReasoningCap::DONE && c.blocks() == 1);
        c.accept(W, true);
        c.accept(THINK, true);
        CHECK(c.state() == ReasoningCap::COUNTING && c.remaining() == 3 && c.blocks() == 2);
        c.accept(W, true); c.accept(W, true); c.accept(W, true);
        CHECK(c.due());
        c.forced_written();
        CHECK(c.state() == ReasoningCap::DONE);
        c.accept(THINK, true);          // a third block after a forced end
        CHECK(c.state() == ReasoningCap::COUNTING && c.blocks() == 3);
    }
    // 7.
    {
        ReasoningCap c({{IM, THINK}}, {{NL, UNTHINK}}, {MSG, NL, UNTHINK}, 50);
        c.accept(THINK, true);
        CHECK(c.state() == ReasoningCap::IDLE);   // only the two-token start counts
        c.accept(IM, true); c.accept(THINK, true);
        CHECK(c.state() == ReasoningCap::COUNTING);
        c.accept(UNTHINK, true);                  // the end without its "\n" is not the end
        CHECK(c.state() == ReasoningCap::COUNTING);
        c.accept(NL, true); c.accept(UNTHINK, true);
        CHECK(c.state() == ReasoningCap::DONE);
    }
    // 8.
    {
        CHECK(!ReasoningCap({{THINK}}, {{UNTHINK}}, {}, 10).armed());
        CHECK(!ReasoningCap({{THINK}}, {}, {MSG, UNTHINK}, 10).armed());
        CHECK(!ReasoningCap({}, {{UNTHINK}}, {MSG, UNTHINK}, 10).armed());
        CHECK(!ReasoningCap({{THINK}}, {{UNTHINK}}, {MSG, UNTHINK}, -1).armed());
        CHECK(ReasoningCap({{THINK}}, {{UNTHINK}}, {MSG, UNTHINK}, 0).armed());
    }
    // 9.
    {
        ReasoningCap c = cap(2);
        for (int i = 0; i < 100; ++i) c.accept(W + (i % 5), true);
        CHECK(c.state() == ReasoningCap::IDLE && !c.due() && c.blocks() == 0);
    }
    std::printf("reasoning_cap_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
