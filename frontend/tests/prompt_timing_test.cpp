// Pro-Strata: frontend/prompt_timing.hpp, print_timing()'s line while a prompt is read. No model, no llama.cpp.
//
//   c++ -std=c++20 -I frontend frontend/tests/prompt_timing_test.cpp -o prompt_timing_test && ./prompt_timing_test
//
// Cases:
//   1. before the engine's first PP line: "waiting for the first piece", the cached progress, the time, and no speed
//      (no "n_tokens" and no "tokens per second")
//   2. after a PP line with the engine's own speed: n_tokens, progress, time, and that speed (not read / t)
//   3. after a PP line from an older engine (no speed): the speed is read / t, as before
//   4. every line starts "slot print_timing: id .. | task .. | prompt processing"
#include "prompt_timing.hpp"

#include <cstdio>
#include <string>

using strata_frontend::PromptTiming;
using strata_frontend::prompt_timing_line;

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static bool starts_with(const std::string & s, const std::string & p) { return s.rfind(p, 0) == 0; }
static bool has(const std::string & s, const std::string & p) { return s.find(p) != std::string::npos; }

int main() {
    // 1: a picture request still being encoded, 91% of the prompt cached, 3.03 s in
    {
        PromptTiming p;
        p.pp_seen  = false;
        p.read     = 0;
        p.progress = 0.91;
        p.t        = 3.03;
        const std::string line = prompt_timing_line(0, 51689, p);
        CHECK(line == "slot print_timing: id  0 | task 51689 | prompt processing, waiting for the first piece, progress = 0.91 (cached), t =   3.03 s");
        CHECK(!has(line, "tokens per second"));
        CHECK(!has(line, "n_tokens"));
    }

    // 2: after a PP line whose speed is 640 tok/s; read / t would say 102.40
    {
        PromptTiming p;
        p.pp_seen    = true;
        p.read       = 512;
        p.progress   = 0.95;
        p.t          = 5.0;
        p.engine_tps = 640.0;
        const std::string line = prompt_timing_line(0, 7, p);
        CHECK(line == "slot print_timing: id  0 | task 7 | prompt processing, n_tokens =    512, progress = 0.95, t =   5.00 s / 640.00 tokens per second");
    }

    // 3: after a PP line from an older engine (no speed): 300 tokens over 2 s
    {
        PromptTiming p;
        p.pp_seen    = true;
        p.read       = 300;
        p.progress   = 0.50;
        p.t          = 2.0;
        p.engine_tps = -1.0;
        const std::string line = prompt_timing_line(0, 8, p);
        CHECK(line == "slot print_timing: id  0 | task 8 | prompt processing, n_tokens =    300, progress = 0.50, t =   2.00 s / 150.00 tokens per second");
    }

    // 4: the start tools look for, in every form
    for (int seen = 0; seen < 2; ++seen) {
        for (double tps : {-1.0, 0.0, 25.5}) {
            PromptTiming p;
            p.pp_seen    = seen == 1;
            p.engine_tps = tps;
            CHECK(starts_with(prompt_timing_line(3, 42, p), "slot print_timing: id  3 | task 42 | prompt processing"));
        }
    }

    if (failures) { std::fprintf(stderr, "%d of %d checks failed\n", failures, checks); return 1; }
    std::printf("prompt_timing_test: %d checks passed\n", checks);
    return 0;
}
