// src/artifact/pack_main.cpp - `strata-pack`: the pack directory `strata` reads, made from a Qwen3.8-Flash-Next
// model's GGUF shards (include/strata/artifact/pack.hpp says what is ported from upstream's tools/iq_pack.py and
// what is not).  CPU only; reads the model in place and writes only into --out.
//
//   strata-pack --gguf <model>-00001-of-0000N.gguf --out <pack> [--compat-bf16]
#include "strata/artifact/pack.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {
int usage(const char* why) {
    if (why != nullptr) std::fprintf(stderr, "strata-pack: %s\n", why);
    std::fprintf(stderr,
                 "usage: strata-pack --gguf <model shard 1> --out <pack directory> [--compat-bf16]\n"
                 "  --compat-bf16  round the small projections the engine reads as BF16 when the file stores them\n"
                 "                 otherwise (Unsloth's files: Q8_0 hyper-connection projections and PLE value);\n"
                 "                 experts, attention, embeddings, the PLE key and the PLE table stay as stored\n"
                 "not ported from upstream's tools/iq_pack.py: --base, --experts-bin, --skip-experts, NVFP4 experts,\n"
                 "the tokenizer directory (unbiased-strata reads the vocabulary from the GGUF)\n");
    return 2;
}
}  // namespace

int main(int argc, char** argv) {
    strata::pack::Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (a == "--gguf") {
            const char* v = next();
            if (v == nullptr) return usage("--gguf needs the model's shard 1");
            o.gguf = v;
        } else if (a == "--out") {
            const char* v = next();
            if (v == nullptr) return usage("--out needs a directory");
            o.out = v;
        } else if (a == "--compat-bf16") {
            o.compat_bf16 = true;
        } else if (a == "--base" || a == "--experts-bin" || a == "--skip-experts") {
            std::fprintf(stderr, "strata-pack: %s is not ported from tools/iq_pack.py (see pack.hpp)\n", a.c_str());
            return 2;
        } else if (a == "-h" || a == "--help") {
            return usage(nullptr);
        } else {
            return usage(("unknown option " + a).c_str());
        }
    }
    if (o.gguf.empty() || o.out.empty()) return usage("--gguf and --out are required");
    std::string log, err;
    const bool ok = strata::pack::make_pack(o, log, err);
    std::fputs(log.c_str(), stdout);
    if (!ok) {
        std::fprintf(stderr, "strata-pack: %s\n", err.c_str());
        return 1;
    }
    return 0;
}
