// include/strata/program/auto_setup.hpp - what `strata --serve` sets up by itself at start (Pro-Strata, 14 November
// 2026): the settings the front end used to fix from the Steam Deck's measurements, now chosen by the engine from what
// it reads on the machine it runs on. A setting the command line or the environment gives is never changed; every
// choice is printed with its reason (generate.cpp, "strata auto:"). Header-only rules, no GPU, no files: the reading is
// generate.cpp's, the deciding is here, so tests/program/auto_setup_test.cpp can hold each rule to its numbers.
//
// Tried and NOT kept (RTX 3080 VM, Qwen3.8 UD-IQ3_XXS with MTP, the same answers in every pair, 14 November 2026): a
// 1,536 MiB reserve on a large card with its own memory (no faster; a short answer 2.18-2.40 tok/s against 2.52-2.55 at
// the default 700, fewer cache slots), and 2 I/O threads instead of 8 on a drive that reads no faster in parallel (the
// same speeds). Neither is chosen; both stay options (--vram-reserve-mib, STRATA_IO_PF_THREADS).
#pragma once

#include <cstdint>
#include <string>

namespace strata::program::auto_setup {

/// What was read from the machine.
struct Machine {
    bool integrated = false;             ///< the GPU shares the system's memory (cudaDeviceProp::integrated: an APU)
    uint64_t vram_total = 0;             ///< bytes; 0 = unknown (printed only)
    bool experts_from_storage = false;   ///< --mmap-experts: experts the GPU cache lacks are read from the model file
    bool linux_host = false;             ///< the file tier's whole-expert reads (STRATA_IO_PREFETCH) are Linux code
};

/// What the command line or the environment already set: those are kept as given.
struct Given {
    bool reserve = false;      ///< --vram-reserve-mib
    bool io_prefetch = false;  ///< STRATA_IO_PREFETCH
    bool io_ahead = false;     ///< STRATA_IO_PF_AHEAD
};

struct Choice {
    int reserve_mib = -1;         ///< -1: the engine's own default stays
    std::string reserve_why;
    bool io_prefetch = false;     ///< set STRATA_IO_PREFETCH=1
    bool io_ahead_off = false;    ///< set STRATA_IO_PF_AHEAD=0
    std::string io_why;
};

/// The reserve on a GPU that shares the system's memory. On the Steam Deck (8 GiB GTT, Qwen3.8 UD-IQ3_XXS, 16K) the
/// auto cache with the default 700 MiB reached 7.9 GiB while it loaded; 1,200 held at 7.5 GiB with the context
/// filled (the front end's value since 13 November 2026, now the engine's).
constexpr int kSharedMemoryReserveMib = 1200;

inline Choice choose(const Machine& m, const Given& g) {
    Choice c;
    if (!g.reserve && m.integrated) {
        c.reserve_mib = kSharedMemoryReserveMib;
        c.reserve_why = "this GPU shares the system's memory: the default 700 MiB let the cache take a Steam Deck's "
                        "GTT to 7.9 of 8 GiB";
    }
    if (!g.io_prefetch && m.experts_from_storage && m.linux_host) {
        c.io_prefetch = true;
        c.io_why = "the experts are read from storage: whole-expert reads on I/O threads, not page faults (Steam Deck: "
                   "1.04 -> 1.58 tok/s, the same answer)";
        if (!g.io_ahead) c.io_ahead_off = true;   // reading ahead mispredicted half its reads (Deck, VM: slower)
    }
    return c;
}

}  // namespace strata::program::auto_setup
