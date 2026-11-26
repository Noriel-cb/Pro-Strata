// src/poly/profile.hpp - Pro-Strata: expert profile loader for strata-poly.
//
// Reads both strata-poly's text format ("layer expert count" per line) and strata's shipped binary STRP v1 format
// (src/core/expert_cache.cpp:74-141), sniffing the 4-byte "STRP" magic. Binary STRP files are validated against the
// model's (n_layer, n_expert) geometry so a profile for a different model is refused clearly rather than misread, and
// converted to descending synthetic counts (n_ranked - rank) that preserve their exact order in fill_expert_cache().
// Pure C++ (no GPU/CUDA), tested on the host by poly_phase1_test.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::poly {

/// Load an expert profile from `path` into `out` (sized n_layer * n_expert on success).
/// Returns true if the file was loaded or does not exist (missing text profile is not an error: the first run writes
/// it, leaving `out` unchanged and `loaded = false`). Returns false with `err` populated only on a malformed or
/// wrong-geometry binary STRP file. `is_binary` is set true when a STRP binary profile was loaded so save_profile()
/// does not overwrite a shipped read-only STRP file with text.
inline bool read_expert_profile_any(const std::string& path, int n_layer, int n_expert,
                                    std::vector<int64_t>& out, bool& is_binary, bool& loaded, std::string& err,
                                    int base_layers = 0) {
    is_binary = false;
    loaded = false;
    err.clear();
    if (n_layer <= 0 || n_expert <= 0) {
        err = "read_expert_profile: invalid model geometry";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return true;   // missing file is allowed for text profiles (created on save_profile())

    char magic[4] = {};
    const size_t nmagic = std::fread(magic, 1, 4, f);
    if (nmagic == 4 && std::memcmp(magic, "STRP", 4) == 0) {
        is_binary = true;
        uint32_t hdr[5] = {};
        if (std::fread(hdr, 4, 5, f) != 5) {
            std::fclose(f);
            err = "read_expert_profile: " + path + " is too short to hold a STRP header";
            return false;
        }
        const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
        if (version != 1) {
            std::fclose(f);
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "read_expert_profile: %s is a version %u profile; this engine reads version 1",
                          path.c_str(), version);
            err = buf;
            return false;
        }
        const bool nl_ok = (int64_t) nl == (int64_t) n_layer ||
                           (base_layers > 0 && base_layers <= n_layer && (int64_t) nl == (int64_t) base_layers);
        if (!nl_ok || (int64_t) ne != (int64_t) n_expert) {
            std::fclose(f);
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "read_expert_profile: %s is %ux%u but this model is %dx%d",
                          path.c_str(), nl, ne, n_layer, n_expert);
            err = buf;
            return false;
        }
        if (n_ranked > want || (uint64_t) n_ranked > (uint64_t) n_layer * (uint64_t) n_expert) {
            std::fclose(f);
            err = "read_expert_profile: " + path + " claims more ranked pairs than slots";
            return false;
        }
        std::vector<uint16_t> raw((size_t) n_ranked * 2);
        if (n_ranked > 0 && std::fread(raw.data(), 2, raw.size(), f) != raw.size()) {
            std::fclose(f);
            err = "read_expert_profile: " + path + " ranked list is truncated";
            return false;
        }
        std::fclose(f);
        out.assign((size_t) n_layer * (size_t) n_expert, 0);
        for (uint32_t i = 0; i < n_ranked; ++i) {
            const int l = (int) raw[(size_t) i * 2];
            const int e = (int) raw[(size_t) i * 2 + 1];
            if (l < 0 || l >= n_layer || e < 0 || e >= n_expert) {
                char buf[256];
                std::snprintf(buf, sizeof buf,
                              "read_expert_profile: %s pair %u is (layer %d, expert %d), out of range",
                              path.c_str(), i, l, e);
                err = buf;
                return false;
            }
            const size_t idx = (size_t) l * (size_t) n_expert + (size_t) e;
            // First appearance wins if a profile lists an expert twice; strictly descending preserves rank order.
            if (out[idx] == 0) out[idx] = (int64_t) (n_ranked - i);
        }
        loaded = true;
        return true;
    }

    // Text format: "layer expert count" per line
    std::rewind(f);
    out.assign((size_t) n_layer * (size_t) n_expert, 0);
    int il = 0, e = 0;
    long long n = 0;
    while (std::fscanf(f, "%d %d %lld", &il, &e, &n) == 3) {
        if (il >= 0 && il < n_layer && e >= 0 && e < n_expert && n > 0)
            out[(size_t) il * (size_t) n_expert + (size_t) e] = n;
    }
    std::fclose(f);
    loaded = true;
    return true;
}

}  // namespace strata::poly
