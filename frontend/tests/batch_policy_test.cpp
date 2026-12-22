// Pro-Strata: unit tests for frontend/batch_policy.hpp (slot affinity, BYIELD preemption, batch->solo demotion).
// No GPU, no model, no llama.cpp.
#include "batch_policy.hpp"

#include <cstdio>
#include <vector>

using namespace strata_frontend;

static int checks = 0;
static int failures = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

int main() {
    // 1. common_prefix_len
    {
        const std::vector<int32_t> a = {1, 2, 3, 4};
        const std::vector<int32_t> b = {1, 2, 9, 4};
        const std::vector<int32_t> c = {};
        CHECK(common_prefix_len(a, b) == 2);
        CHECK(common_prefix_len(a, a) == 4);
        CHECK(common_prefix_len(a, c) == 0);
    }

    // 2. pick_batch_slot: empty first, then longest prefix affinity, then LRU
    {
        const std::vector<int32_t> p0 = {10, 20, 30, 40};
        const std::vector<int32_t> p1 = {10, 20, 99};
        const std::vector<int32_t> p2 = {50, 60};
        const std::vector<int32_t> empty;

        // all empty -> picks lowest index (0)
        std::vector<SlotAffinityInfo> slots = {
            {true, &empty, 0},
            {true, &empty, 0},
            {true, &empty, 0},
        };
        CHECK(pick_batch_slot(slots, p0) == 0);

        // slot 0 busy, 1 & 2 empty -> picks 1
        slots[0].idle = false;
        CHECK(pick_batch_slot(slots, p0) == 1);

        // prefix match beats empty slot: slot 2 has prefix {10, 20, 30, 40}, slot 1 is empty
        slots = {
            {false, &p2, 5},
            {true,  &empty, 0},
            {true,  &p0, 3},
        };
        CHECK(pick_batch_slot(slots, {10, 20, 30, 40, 50}) == 2);

        // longer prefix wins over shorter prefix
        slots = {
            {true, &p1, 10},   // 2 tokens match
            {true, &p0, 2},    // 4 tokens match
        };
        CHECK(pick_batch_slot(slots, {10, 20, 30, 40, 99}) == 1);

        // tie on prefix length -> most recently used wins
        slots = {
            {true, &p1, 4},
            {true, &p1, 9},
        };
        CHECK(pick_batch_slot(slots, {10, 20, 77}) == 1);

        // no prefix match, all used -> LRU (smallest last_used_seq) wins
        slots = {
            {true, &p0, 12},
            {true, &p1, 5},
            {true, &p2, 8},
        };
        CHECK(pick_batch_slot(slots, {999, 888}) == 1);

        // no idle slots -> -1
        slots[0].idle = slots[1].idle = slots[2].idle = false;
        CHECK(pick_batch_slot(slots, p0) == -1);
    }

    // 3. should_byield: short prompt < half remaining, > 2048 left, text-only, <= 2 yields, free slot required
    {
        CHECK(should_byield(10000, 500, false, false, 0, true));
        CHECK(should_byield(10000, 4999, false, false, 1, true));
        CHECK(!should_byield(10000, 5000, false, false, 0, true));   // not strictly less than half
        CHECK(!should_byield(2048, 100, false, false, 0, true));     // <= kMinYieldRemainingTokens
        CHECK(!should_byield(10000, 100, true, false, 0, true));     // images cannot yield
        CHECK(!should_byield(10000, 100, false, true, 0, true));     // already sent
        CHECK(!should_byield(10000, 100, false, false, 2, true));    // hit max yields cap
        CHECK(!should_byield(10000, 100, false, false, 0, false));   // no other free slot for short req
    }

    // 4. should_demote_to_solo
    {
        CHECK(should_demote_to_solo(true, false, true, 1, 0, 100, 0));
        CHECK(should_demote_to_solo(true, false, true, 1, 0, 33, 1));
        CHECK(!should_demote_to_solo(false, false, true, 1, 0, 100, 0));  // disabled
        CHECK(!should_demote_to_solo(true, true, true, 1, 0, 100, 0));    // control busy
        CHECK(!should_demote_to_solo(true, false, false, 1, 0, 100, 0));  // tasks waiting
        CHECK(!should_demote_to_solo(true, false, true, 2, 0, 100, 0));   // 2 slots decoding
        CHECK(!should_demote_to_solo(true, false, true, 1, 1, 100, 0));   // another slot stopping/yielded
        CHECK(!should_demote_to_solo(true, false, true, 1, 0, 32, 0));    // too few tokens left
        CHECK(!should_demote_to_solo(true, false, true, 1, 0, 100, 2));   // max demotes reached
    }

    std::printf("batch_policy_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
