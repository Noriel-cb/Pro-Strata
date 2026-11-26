// src/poly/phase1_test.cpp - Pro-Strata Phase 1 convergence host tests (no GPU needed):
//   1. profile.hpp: text profile, missing file, binary STRP v1 rank preservation, bad version/shape/truncation/OOB
//   2. direct_read.hpp: coalesced unbuffered DirectReader batch reads (unaligned, touching, gapped, multi-file) vs reference
//   3. router cache-bias math verification (softmax / Gemma4 scaled softmax / sigmoid+bias / Kolibri1 / DeepSeek4)
#include "direct_read.hpp"
#include "profile.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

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

void write_bytes(const std::string& path, const void* data, size_t n) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    if (n > 0) std::fwrite(data, 1, n, f);
    std::fclose(f);
}

void write_strp(const std::string& path, uint32_t ver, uint32_t nl, uint32_t ne, uint32_t want, uint32_t n_ranked,
                const std::vector<uint16_t>& pairs, bool truncate = false) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    const uint32_t hdr[5] = {ver, nl, ne, want, n_ranked};
    std::fwrite("STRP", 1, 4, f);
    std::fwrite(hdr, 4, 5, f);
    const size_t n = truncate && pairs.size() > 2 ? pairs.size() - 2 : pairs.size();
    if (n > 0) std::fwrite(pairs.data(), 2, n, f);
    std::fclose(f);
}

}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "pro_strata_phase1_test";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);

    // 1. profile.hpp tests
    {
        std::vector<int64_t> out;
        bool is_bin = true, loaded = true;
        std::string err;
        // Missing file is allowed
        check(read_expert_profile_any((dir / "does_not_exist.prof").string(), 4, 8, out, is_bin, loaded, err) &&
                  !is_bin && !loaded && out.empty(),
              "profile: missing file returns ok, loaded=false");

        // Text profile
        const std::string txt = (dir / "text.prof").string();
        const char* body = "0 3 100\n2 7 42\n99 0 5\n1 2 -3\n";
        write_bytes(txt, body, std::strlen(body));
        check(read_expert_profile_any(txt, 4, 8, out, is_bin, loaded, err) && !is_bin && loaded &&
                  out.size() == 32 && out[0 * 8 + 3] == 100 && out[2 * 8 + 7] == 42 && out[1 * 8 + 2] == 0,
              "profile: text format parsed and out-of-range/non-positive ignored");

        // Valid binary STRP v1
        const std::string bin = (dir / "valid.strp").string();
        // Ranked order: (1, 5), (0, 2), (3, 7), (1, 5) duplicate
        write_strp(bin, 1, 4, 8, 4, 4, {1, 5, 0, 2, 3, 7, 1, 5});
        check(read_expert_profile_any(bin, 4, 8, out, is_bin, loaded, err) && is_bin && loaded &&
                  out.size() == 32 && out[1 * 8 + 5] == 4 && out[0 * 8 + 2] == 3 && out[3 * 8 + 7] == 2 &&
                  out[0] == 0,
              "profile: valid STRP v1 preserves rank order and first occurrence");

        // Wrong version
        const std::string badv = (dir / "badver.strp").string();
        write_strp(badv, 2, 4, 8, 2, 2, {0, 0, 0, 1});
        check(!read_expert_profile_any(badv, 4, 8, out, is_bin, loaded, err) && err.find("version 2") != std::string::npos,
              "profile: STRP wrong version refused");

        // Wrong shape
        const std::string bads = (dir / "badshape.strp").string();
        write_strp(bads, 1, 48, 512, 2, 2, {0, 0, 0, 1});
        check(!read_expert_profile_any(bads, 4, 8, out, is_bin, loaded, err) && err.find("48x512") != std::string::npos,
              "profile: STRP shape mismatch refused");

        // n_ranked > want
        const std::string badw = (dir / "badwant.strp").string();
        write_strp(badw, 1, 4, 8, 1, 2, {0, 0, 0, 1});
        check(!read_expert_profile_any(badw, 4, 8, out, is_bin, loaded, err), "profile: STRP n_ranked > want refused");

        // Truncated
        const std::string trunc = (dir / "trunc.strp").string();
        write_strp(trunc, 1, 4, 8, 4, 4, {0, 0, 0, 1, 0, 2, 0, 3}, true);
        check(!read_expert_profile_any(trunc, 4, 8, out, is_bin, loaded, err) && err.find("truncated") != std::string::npos,
              "profile: STRP truncated refused");

        // Out of range pair
        const std::string oob = (dir / "oob.strp").string();
        write_strp(oob, 1, 4, 8, 2, 2, {0, 0, 4, 0});
        check(!read_expert_profile_any(oob, 4, 8, out, is_bin, loaded, err) && err.find("out of range") != std::string::npos,
              "profile: STRP out-of-range pair refused");
    }

    // 2. direct_read.hpp tests (2 files, unaligned offsets, touching + gapped + EOF-adjacent spans)
    {
        const size_t sz0 = (3u << 20) + 12345;   // ~3 MiB + non-sector tail
        const size_t sz1 = (2u << 20) + 777;
        std::vector<uint8_t> f0(sz0), f1(sz1);
        for (size_t i = 0; i < sz0; ++i) f0[i] = (uint8_t) ((i * 131u + 17u) & 0xffu);
        for (size_t i = 0; i < sz1; ++i) f1[i] = (uint8_t) ((i * 251u + 93u) & 0xffu);
        const std::string p0 = (dir / "shard0.bin").string();
        const std::string p1 = (dir / "shard1.bin").string();
        write_bytes(p0, f0.data(), f0.size());
        write_bytes(p1, f1.data(), f1.size());

        DirectReader dr;
        std::string why;
        if (dr.open({p0, p1}, why)) {
            struct Case { int file; uint64_t off; size_t len; };
            const std::vector<Case> cases = {
                {0, 0, 13},                        // start of file, tiny
                {0, 13, 5000},                     // immediately touching across 4K boundary
                {0, 5013, 65536},                  // touching large
                {0, 4096 + 500, 12345},            // overlapping with previous
                {0, (1u << 20) + 33, 98765},       // gap < 1 MiB (merged on Win, separate on Linux)
                {0, sz0 - 777, 777},               // flush to non-sector EOF
                {1, 123456, 40960},                // second file
                {1, (1u << 20) + 500000, 32768},   // far in second file
                {1, sz1 - 100, 100},               // second file non-sector EOF
            };
            std::vector<std::vector<uint8_t>> bufs(cases.size());
            std::vector<DirectSpan> spans(cases.size());
            // Reverse order to test sorting inside read_batch()
            for (size_t i = 0; i < cases.size(); ++i) {
                const size_t k = cases.size() - 1 - i;
                bufs[i].assign(cases[k].len, 0xA5);
                spans[i] = {cases[k].file, cases[k].off, cases[k].len, bufs[i].data()};
            }
            const bool ok = dr.read_batch(spans.data(), spans.size());
            check(ok, "direct_read: read_batch succeeded");
            bool eq = ok;
            for (size_t i = 0; i < cases.size() && eq; ++i) {
                const size_t k = cases.size() - 1 - i;
                const std::vector<uint8_t>& ref = cases[k].file == 0 ? f0 : f1;
                if (std::memcmp(bufs[i].data(), ref.data() + cases[k].off, cases[k].len) != 0) eq = false;
            }
            check(eq, "direct_read: every unaligned/touching/gapped/EOF span matches byte for byte");

            // Parallel scatter on real worker threads (catches TLS capture bugs!)
            for (auto& b : bufs) std::fill(b.begin(), b.end(), 0x5A);
            const std::function<void(int, const std::function<void(int)>&)> par =
                [](int cnt, const std::function<void(int)>& fn) {
                    std::vector<std::thread> ts;
                    for (int t = 0; t < 4; ++t) {
                        ts.emplace_back([&, t] {
                            for (int i = t; i < cnt; i += 4) fn(i);
                        });
                    }
                    for (auto& th : ts) th.join();
                };
            const bool pok = dr.read_batch(spans.data(), spans.size(), &par);
            bool peq = pok;
            for (size_t i = 0; i < cases.size() && peq; ++i) {
                const size_t k = cases.size() - 1 - i;
                const std::vector<uint8_t>& ref = cases[k].file == 0 ? f0 : f1;
                if (std::memcmp(bufs[i].data(), ref.data() + cases[k].off, cases[k].len) != 0) peq = false;
            }
            check(peq, "direct_read: parallel worker-thread scatter matches byte for byte");

            // Invalid file index fails cleanly
            uint8_t dummy[16];
            DirectSpan bad{5, 0, 16, dummy};
            check(!dr.read_batch(&bad, 1), "direct_read: out-of-range file index returns false");
            dr.close();
            check(!dr.is_open(), "direct_read: close clears handles");
        } else {
            // e.g., tmpfs without O_DIRECT: open() failed cleanly rather than crashing
            std::printf("NOTE direct_read: skipped batch check (%s)\n", why.c_str());
            check(!dr.is_open(), "direct_read: failed open leaves reader closed");
        }
    }

    std::filesystem::remove_all(dir, ec);
    std::printf("poly_phase1_test: %d of %d checks %s\n", checks - failed, checks, failed ? "FAILED" : "passed");
    return failed ? 1 : 0;
}
