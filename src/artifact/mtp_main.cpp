// src/artifact/mtp_main.cpp - `strata-mtp`: the files `strata --mtp DIR` reads (Qwen3.8-Flash-Next's draft layer),
// made from a GGUF that carries the layer (include/strata/artifact/mtp_rt.hpp says what is ported from upstream's
// tools/mtp_pack.py and tools/mtp_rt.py, and what a GGUF leaves to choose).  CPU only; reads the GGUF in place and
// writes only into --out.
//
//   strata-mtp --gguf mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf --out <dir> [--draft-vocab data/draft_vocab.bin]
#include "strata/artifact/mtp_rt.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int usage(const char* why) {
    if (why != nullptr) std::fprintf(stderr, "strata-mtp: %s\n", why);
    std::fprintf(stderr,
                 "usage: strata-mtp --gguf <the draft layer's GGUF> --out <directory> [options]\n"
                 "  --draft-vocab FILE              copy FILE (int32 token ids, such as data/draft_vocab.bin) as\n"
                 "                                  draft_vocab.bin; without it, give strata --mtp-draft-vocab\n"
                 "  --fc-order embedding-first|hidden-first\n"
                 "                                  which half of eh_proj is fc_embedding (default embedding-first)\n"
                 "  --prefc-plus-one on|off         add 1 to pre_fc_norm_embedding/hidden (default off: llama.cpp's\n"
                 "                                  converter already did)\n"
                 "  --threads N                     experts quantized at once (default: the CPU's threads)\n"
                 "then: strata ... --mtp <directory> --spec 2 (or more)\n");
    return 2;
}
}  // namespace

int main(int argc, char** argv) {
    strata::mtp::Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        const char* v = nullptr;
        if (a == "--gguf" || a == "--out" || a == "--draft-vocab" || a == "--fc-order" || a == "--prefc-plus-one" ||
            a == "--threads") {
            v = next();
            if (v == nullptr) return usage((a + " needs a value").c_str());
        }
        if (a == "--gguf") o.gguf = v;
        else if (a == "--out") o.out = v;
        else if (a == "--draft-vocab") o.draft_vocab = v;
        else if (a == "--fc-order") {
            const std::string s = v;
            if (s != "embedding-first" && s != "hidden-first") return usage("--fc-order takes embedding-first or hidden-first");
            o.hidden_first = s == "hidden-first";
        } else if (a == "--prefc-plus-one") {
            const std::string s = v;
            if (s != "on" && s != "off") return usage("--prefc-plus-one takes on or off");
            o.prefc_plus_one = s == "on";
        } else if (a == "--threads") {
            o.threads = std::atoi(v);
            if (o.threads <= 0) return usage("--threads takes a positive number");
        } else if (a == "-h" || a == "--help") {
            return usage(nullptr);
        } else {
            return usage(("unknown option " + a).c_str());
        }
    }
    if (o.gguf.empty() || o.out.empty()) return usage("--gguf and --out are required");
    std::string log, err;
    const bool ok = strata::mtp::make_rt(o, log, err);
    std::fputs(log.c_str(), stdout);
    if (!ok) {
        std::fprintf(stderr, "strata-mtp: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
