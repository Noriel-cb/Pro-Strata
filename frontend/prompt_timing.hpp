// Pro-Strata: the words of print_timing()'s line while a prompt is read (strata_context.cpp). The engine reports the
// prompt in pieces, one PP line after each piece is read. Before the first PP line nothing new has been read, so the
// line says it is waiting and gives no speed (the old "n_tokens = 0 ... 0.00 tokens per second" was misread as a
// stall). After it, the speed is the engine's own figure from its last PP line (tokens read fresh per second of
// reading); an engine whose PP line has no speed falls back to the tokens read over the time since the request began.
// The line keeps llama-server's start, "slot print_timing: id .. | task .. | prompt processing", for tools that look
// for it.
//
// No llama.cpp here, so frontend/tests/prompt_timing_test.cpp runs it with no model.
#pragma once

#include <cstdio>
#include <string>

namespace strata_frontend {

struct PromptTiming {
    bool      pp_seen    = false;   // a PP line came for this request
    long long read       = 0;       // prompt tokens read so far, the cached ones not counted
    double    progress   = 0.0;     // how far through the prompt, the cached part included (0..1)
    double    t          = 0.0;     // seconds since the request began
    double    engine_tps = -1.0;    // the last PP line's tokens per second; below 0 when it had none
};

inline std::string prompt_timing_line(int id, int task, const PromptTiming & p) {
    char buf[256];
    if (!p.pp_seen) {
        std::snprintf(buf, sizeof buf,
                      "slot print_timing: id %2d | task %d | prompt processing, waiting for the first piece, progress = %.2f (cached), t = %6.2f s",
                      id, task, p.progress, p.t);
        return buf;
    }
    const double speed = p.engine_tps >= 0.0 ? p.engine_tps : (p.t > 0.0 ? (double) p.read / p.t : 0.0);
    std::snprintf(buf, sizeof buf,
                  "slot print_timing: id %2d | task %d | prompt processing, n_tokens = %6lld, progress = %.2f, t = %6.2f s / %.2f tokens per second",
                  id, task, p.read, p.progress, p.t, speed);
    return buf;
}

} // namespace strata_frontend
