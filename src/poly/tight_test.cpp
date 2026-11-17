// src/poly/tight_test.cpp - Pro-Strata: plan_tight() and ram_budget_mib() (tight.hpp), on the host.
// The figures are the 9 November 2026 measurements' (UPSTREAM.md, "Tight memory"): Qwen3.6-35B-A3B UD-Q2_K_XL,
// 9.9 GiB of routed experts, on a 20 GB RTX 3080 held to about 4 GB (--vram-reserve-mib 16384) beside 10 GB of RAM.

#include "tight.hpp"

#include <cstdio>
#include <string>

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

constexpr size_t MiB = size_t(1) << 20, GiB = size_t(1) << 30;

// The stand-in: what the card had free, the reserve asked for, the file's experts and other weights.
TightIn stand_in() {
    TightIn in;
    in.card_free = 19600 * MiB;
    in.reserve = 16384 * MiB;
    in.experts = size_t(9.85 * GiB);
    in.other = size_t(2.2 * GiB);
    in.rows = 1690 * MiB;
    in.ram = size_t(9.5 * GiB);
    return in;
}

}  // namespace

int main() {
    // auto
    {
        const TightPlan p = plan_tight(stand_in());
        check(p.on, "the 4 GB / 10 GB stand-in is tight");
        check(p.why.find("fit in VRAM") != std::string::npos && p.why.find("9.5 GiB free") != std::string::npos,
              "its reason names the card and the RAM measured");
    }
    {
        TightIn in = stand_in();
        in.reserve = 768 * MiB;   // the whole 20 GB card: every expert fits
        check(!plan_tight(in).on, "the whole card is not tight");
    }
    {
        TightIn in = stand_in();
        in.ram = 32 * GiB;   // the experts outside VRAM fit in RAM with 4 GiB to spare
        check(!plan_tight(in).on, "a small card beside roomy RAM is not tight");
    }
    {
        TightIn in = stand_in();
        in.integrated = true;
        check(!plan_tight(in).on, "an APU is never tight by auto");
    }
    {
        TightIn in = stand_in();
        in.split = true;
        check(!plan_tight(in).on, "a split is never tight by auto");
    }
    {
        TightIn in = stand_in();
        in.ram = 0;
        check(!plan_tight(in).on, "RAM not known: not tight by auto");
        in = stand_in();
        in.experts = 0;
        check(!plan_tight(in).on, "no experts known: not tight by auto");
    }
    {
        // exactly half of the experts on the card: not tight; one byte less: tight (with RAM short)
        TightIn in = stand_in();
        in.experts = 8 * GiB;
        in.ram = 6 * GiB;
        in.card_free = in.reserve + in.other + in.rows + 4 * GiB;
        check(!plan_tight(in).on, "half of the experts on the card is not tight");
        in.card_free -= 1;
        check(plan_tight(in).on, "under half of the experts on the card, RAM short, is tight");
    }
    {
        // RAM exactly at upstream's line (outside + 4 GiB = free): not tight; one byte less of RAM: tight
        TightIn in = stand_in();
        in.card_free = in.reserve + in.other + in.rows;   // no room: every expert outside
        in.ram = in.experts + kRamHeadroom;
        check(!plan_tight(in).on, "the experts fit with 4 GiB to spare: not tight");
        in.ram -= 1;
        check(plan_tight(in).on, "a byte short of that: tight");
    }
    // the switch wins
    {
        TightIn in = stand_in();
        in.mode = 0;
        check(!plan_tight(in).on, "--tight off");
        in = TightIn{};
        in.mode = 1;
        check(plan_tight(in).on, "--tight on, whatever the machine");
        in.integrated = true;
        in.split = true;
        check(plan_tight(in).on, "--tight on beats the APU and split rules");
    }

    // the RAM rule: upstream's unchanged
    check(ram_budget_mib(size_t(9.0 * GiB), size_t(9.5 * GiB), false, false) ==
              (int64_t) ((size_t(9.5 * GiB) - 4 * GiB) >> 20),
          "upstream: 9.0 GiB outside, 9.5 free: a budget of what is free less 4 GiB");
    check(ram_budget_mib(4 * GiB, 9 * GiB, false, false) == -1, "upstream: 4 GiB outside, 9 free: all mapped");
    check(ram_budget_mib(size_t(9.0 * GiB), size_t(9.5 * GiB), false, true) == -1, "upstream: locked: all of them");
    check(ram_budget_mib(size_t(9.0 * GiB), 0, false, false) == -1, "upstream: RAM not known: all of them");
    check(ram_budget_mib(9 * GiB, 4 * GiB, false, false) == 1024, "upstream: never under 1024 MiB");
    // tight: all mapped with 0.5 GiB to spare, else a budget of what is free less 2 GiB (10 November 2026)
    check(ram_budget_mib(size_t(8.2 * GiB), size_t(9.1 * GiB), true, false) == -1,
          "tight at 10 GB: 8.2 GiB outside, 9.1 free (the validation's): all mapped");
    check(ram_budget_mib(size_t(8.2 * GiB), size_t(8.6 * GiB), true, false) >= 0,
          "tight at 9.5 GB: 8.2 GiB outside, 8.6 free: 0.4 to spare is short of 0.5, a budget");
    check(ram_budget_mib(size_t(8.2 * GiB), size_t(7.7 * GiB), true, false) ==
              (int64_t) ((size_t(7.7 * GiB) - 2 * GiB) >> 20),
          "tight at 8 GB: 8.2 GiB outside, 7.7 free: what is free less 2 GiB");
    check(ram_budget_mib(8 * GiB, size_t(8.5 * GiB), true, false) == -1, "tight: exactly 0.5 GiB to spare: all mapped");
    check(ram_budget_mib(8 * GiB, size_t(8.5 * GiB) - 1, true, false) == (int64_t) ((size_t(6.5 * GiB) - 1) >> 20),
          "tight: a byte short: a budget of what is free less 2 GiB, not 0.5");
    check(ram_budget_mib(9 * GiB, size_t(2.5 * GiB), true, false) == 1024, "tight: never under 1024 MiB");

    std::printf("tight_test: %d of %d checks %s\n", checks - failed, checks, failed ? "FAILED" : "passed");
    return failed ? 1 : 0;
}
