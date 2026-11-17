// Pro-Strata auto-setup's rules (include/strata/program/auto_setup.hpp): no GPU, no model, no files.
#include <cstdio>

#include "strata/program/auto_setup.hpp"

using namespace strata::program::auto_setup;

static int failed = 0, checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    const uint64_t GiB = 1ull << 30;
    // 1. The Steam Deck as the front end set it up (13 November 2026): a GPU that shares the system's memory, the
    //    experts read from storage on Linux -> a 1,200 MiB reserve, whole-expert reads with reading ahead off.
    {
        Machine m;
        m.integrated = true;
        m.vram_total = 8 * GiB;
        m.experts_from_storage = true;
        m.linux_host = true;
        const Choice c = choose(m, Given{});
        CHECK(c.reserve_mib == kSharedMemoryReserveMib && kSharedMemoryReserveMib == 1200);
        CHECK(c.io_prefetch && c.io_ahead_off);
        CHECK(!c.reserve_why.empty() && !c.io_why.empty());
    }
    // 2. A card with its own memory, any size, experts from storage on Linux (the RTX 3080 VM): the engine's own
    //    reserve stays (a 1,536 MiB reserve was tried there and gave no gain, 14 November 2026); whole-expert reads.
    for (const uint64_t vram : {4 * GiB, 8 * GiB, 16 * GiB, 20 * GiB, 48 * GiB}) {
        Machine m;
        m.vram_total = vram;
        m.experts_from_storage = true;
        m.linux_host = true;
        const Choice c = choose(m, Given{});
        CHECK(c.reserve_mib == -1 && c.reserve_why.empty());
        CHECK(c.io_prefetch && c.io_ahead_off);
    }
    // 3. A model that fits in RAM keeps the fast path: nothing is read from storage, so no file-tier setting is made,
    //    on a card with its own memory nothing at all; a shared-memory GPU still keeps its reserve.
    {
        Machine m;
        m.vram_total = 24 * GiB;
        m.experts_from_storage = false;
        m.linux_host = true;
        Choice c = choose(m, Given{});
        CHECK(c.reserve_mib == -1);
        CHECK(!c.io_prefetch && !c.io_ahead_off && c.io_why.empty());
        m.integrated = true;
        c = choose(m, Given{});
        CHECK(c.reserve_mib == 1200 && !c.io_prefetch);
    }
    // 4. Off Linux the file tier's whole-expert reads are not there to choose (Linux code): only the reserve rule.
    {
        Machine m;
        m.integrated = true;
        m.experts_from_storage = true;
        m.linux_host = false;
        const Choice c = choose(m, Given{});
        CHECK(c.reserve_mib == 1200);
        CHECK(!c.io_prefetch && !c.io_ahead_off);
    }
    // 5. What is given is kept: the reserve, and each variable on its own.
    {
        Machine m;
        m.integrated = true;
        m.experts_from_storage = true;
        m.linux_host = true;
        Given g;
        g.reserve = true;
        Choice c = choose(m, g);
        CHECK(c.reserve_mib == -1 && c.reserve_why.empty());
        CHECK(c.io_prefetch);   // the reserve given changes nothing else
        g = Given{};
        g.io_prefetch = true;   // given (on or off): never set again, and the read-ahead with it is left alone
        c = choose(m, g);
        CHECK(!c.io_prefetch && !c.io_ahead_off && c.reserve_mib == 1200);
        g = Given{};
        g.io_ahead = true;
        c = choose(m, g);
        CHECK(c.io_prefetch && !c.io_ahead_off);
    }
    std::printf("auto_setup_test: %d checks, %d failed\n", checks, failed);
    return failed == 0 ? 0 : 1;
}
