// Pro-Strata: frontend/engine_route.hpp, the engine for a model and the translation of strata-poly's options for
// `strata`. No model, no GPU, no llama.cpp.
//
//   c++ -std=c++20 -I frontend frontend/tests/route_test.cpp -o route_test && ./route_test [scratch dir]
//
// Cases:
//   1. a model strata-poly runs, given to strata-poly: started as given, its options untouched
//   2. `--engine strata` (any name but strata-poly): started as given, whatever the model
//   3. a qwen4exp model given to strata-poly with PROMPIT's line and the Steam Deck app's options: `strata` beside it,
//      every option translated or dropped by name, nothing of strata-poly's passed, the environment it gets
//      3c: --cache-bias is STRATA_ROUTE_PRIOR; 3d: a projector (--mmproj) starts `strata` with --vision; 3e: experts
//      read from the disk get STRATA_PREFILL_STREAM_MIN=16384 unless it is already set; 3f: on Linux they also get
//      --resident-budget-gib 2 and STRATA_PROMPT_DIRECT=1 unless STRATA_PROMPT_DIRECT is already set, and with those
//      STRATA_PREFILL_STREAM_MIN=5120 (16384 when the operator set STRATA_PROMPT_DIRECT); 3g: on Windows they get
//      --resident-budget-gib 2 alone (no STRATA_PROMPT_DIRECT, STRATA_PREFILL_STREAM_MIN=16384) unless
//      STRATA_PROMPT_DIRECT is already set; 3h: a --resident-budget-gib N in the options (PROMPIT's RAM CACHE) is
//      asked for in place of 2 on both, also beside the operator's STRATA_PROMPT_DIRECT; 0 asks for none and turns the
//      unbuffered reads off (16384); not passed with the experts in RAM or on another system; anything but 0 to 1024
//      refused, in --plan too
//   4. --kv: q8_0 is int8, fp16 stays, q4_0 (or q4) and k8v4 pass as strata's own, anything else refused; none given
//      is int8
//   5. no `strata` beside the strata-poly asked for: refused, naming the folder
//   6. the experts in RAM (no --mmap-experts) or neither Linux nor Windows: no whole-expert read switches
//   7. guessing: --lookup N > 0 and --no-draft keep strata's own repeats, --lookup 0 turns them off; --draft-model
//      without a draft layer made from it is not passed
//   8. the pack's stamp: ready only with its last file and this model's stamp
//   9. profiles: the shape check, and the plain profile's bytes as strata reads them
//  10. the MTP draft layer: --draft-model with its files made gives --mtp and --mtp-hnorm stream, --no-draft (before
//      or after it) leaves it out, a file not used says why; PROMPIT's line has none; its files' stamp as the pack's;
//      the verify window 3 (--spec-min-p 0.5) with the layer, 2 without
//  11. --plan for a qwen4exp model (strata_plan): the contract's lines, every cache it lists is one a start passes, its
//      kv8 is strata's int8, the refusal is route_engine's own words, nothing is made (no pack, profile or cache named)
//  12. Windows (os_rules.hpp, checked on any system): strata-poly asked for by a Windows path with a space and
//      ".exe" is strata-poly; a file written twice holds the second text (the replace that std::rename refuses there)
#include "engine_route.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#ifdef _WIN32
#include <filesystem>
#include <system_error>
#else
#include <sys/stat.h>
#endif

using namespace strata_frontend;

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static bool has(const std::vector<std::string> & v, const std::string & x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

static bool note_has(const Route & r, const std::string & part) {
    for (const std::string & n : r.notes) {
        if (n.find(part) != std::string::npos) {
            return true;
        }
    }
    return false;
}

static std::string env_of(const Route & r, const std::string & k) {
    for (const auto & [a, b] : r.env) {
        if (a == k) {
            return b;
        }
    }
    return "<unset>";
}

static RouteFacts q38() {
    RouteFacts f;
    f.arch = "qwen4exp";
    f.model = "/m/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf";
    f.requested = "/e/run/strata-poly";
    f.sibling_strata = "/e/run/strata";
    f.pack_dir = "/c/pro-strata/packs/q38";
    f.profile = "/e/data/expert-profile.bin";
    f.expert_cache = "auto";
    f.mmap_experts = true;
    return f;
}

// PROMPIT's line for strata-poly (prompit_engine.ts strataArgs + strataPlan, DECODING Plain) and the Deck app's options
static const std::vector<std::string> prompit_line = {
    "--max-context", "16384", "--model", "/m/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf", "--threads", "8",
    "--no-draft", "--lookup", "0",
    "--tail-skip", "4", "--prompt-batch", "256", "--stage-mib", "128", "--vram-reserve-mib", "2048", "--window", "2",
    "--expert-profile", "/home/user/strata/profiles/qwen3.6-35b-a3b.txt"};

int main(int argc, char ** argv) {
    // 1. strata-poly's own model
    {
        RouteFacts f = q38();
        f.arch = "qwen35moe";
        const Route r = route_engine(f, prompit_line);
        CHECK(r.error.empty());
        CHECK(!r.routed && r.poly);
        CHECK(r.engine == "/e/run/strata-poly");
        CHECK(r.args == prompit_line);
        CHECK(r.env.empty() && r.notes.empty());
        f.arch = "glm5-next";
        CHECK(route_engine(f, prompit_line).engine == "/e/run/strata-poly");
        f.arch = "an-architecture-nobody-runs";   // strata-poly refuses it in its own words
        CHECK(route_engine(f, prompit_line).engine == "/e/run/strata-poly" && route_engine(f, prompit_line).error.empty());
    }
    // 2. another engine named: as given
    {
        RouteFacts f = q38();
        f.requested = "/e/run/strata";
        const std::vector<std::string> a = {"--pack", "/p", "--native", "/m/x.gguf"};
        const Route r = route_engine(f, a);
        CHECK(!r.routed && !r.poly && r.engine == "/e/run/strata" && r.args == a);
        f.requested = "/e/run/strata-poly-old";   // the name decides, not a part of it
        CHECK(!route_engine(f, a).routed);
    }
    // 3. qwen4exp through strata-poly, PROMPIT's line
    {
        const Route r = route_engine(q38(), prompit_line);
        CHECK(r.error.empty());
        CHECK(r.routed && !r.poly);
        CHECK(r.engine == "/e/run/strata");
        const std::vector<std::string> want = {
            "--max-context", "16384", "--pack", "/c/pro-strata/packs/q38", "--native",
            "/m/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf", "--kv", "int8", "--spec", "2", "--prefill", "auto",
            "--expert-profile", "/e/data/expert-profile.bin", "--expert-cache", "auto", "--vram-reserve-mib", "2048",
            "--mmap-experts", "--suffix-draft", "0"};
        CHECK(r.args == want);
        // only options strata knows (generate.cpp's parser refuses any other)
        const std::set<std::string> strata_knows = {"--max-context", "--pack", "--native", "--kv", "--spec", "--prefill",
                                                    "--expert-profile", "--expert-cache", "--mmap-experts", "--suffix-draft",
                                                    "--vram-reserve-mib"};
        for (const std::string & a : r.args) {
            if (a.rfind("--", 0) == 0) {
                CHECK(strata_knows.count(a) == 1);
            }
        }
        CHECK(!has(r.args, "/home/user/strata/profiles/qwen3.6-35b-a3b.txt"));
        CHECK(env_of(r, "STRATA_ROUTE_TAIL_SKIP") == "4");
        // the file tier's reads are strata's own choice now (auto-setup), never this front end's
        CHECK(env_of(r, "STRATA_IO_PREFETCH") == "<unset>");
        CHECK(env_of(r, "STRATA_IO_PF_AHEAD") == "<unset>");
        CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN") == "16384");   // experts from the disk (3e)
        CHECK(r.env.size() == 2);
        for (const char * dropped : {"--threads 8", "--prompt-batch 256", "--stage-mib 128", "--window 2",
                                     "--expert-profile /home/user/strata/profiles/qwen3.6"}) {
            CHECK(note_has(r, dropped));
        }
        CHECK(!note_has(r, "--vram-reserve-mib"));
        CHECK(note_has(r, "--kv: strata keeps an int8 cache"));
    }
    // 3b. the reserve: the options' is passed once; with none, none is (strata's auto-setup chooses it)
    {
        RouteFacts f = q38();
        Route r = route_engine(f, prompit_line);
        auto at = std::find(r.args.begin(), r.args.end(), "--vram-reserve-mib");
        CHECK(at != r.args.end() && at + 1 != r.args.end() && *(at + 1) == "2048");
        CHECK(std::count(r.args.begin(), r.args.end(), "--vram-reserve-mib") == 1);
        const std::vector<std::string> bare = {"--max-context", "16384", "--model", "/m/x.gguf"};
        r = route_engine(f, bare);
        CHECK(!has(r.args, "--vram-reserve-mib"));
    }
    // 3c. --cache-bias is strata's STRATA_ROUTE_PRIOR (16 November 2026), checked here since strata reads it with atof;
    //     0 sets nothing, and the line without it sets no prior
    {
        std::vector<std::string> a = {"--max-context", "4096", "--model", "/m/x.gguf", "--cache-bias", "0.5"};
        Route r = route_engine(q38(), a);
        CHECK(r.error.empty() && env_of(r, "STRATA_ROUTE_PRIOR") == "0.5" && !has(r.args, "--cache-bias") && !has(r.args, "0.5"));
        CHECK(note_has(r, "STRATA_ROUTE_PRIOR=0.5") && !note_has(r, "not passed to strata"));
        a[5] = "0";
        r = route_engine(q38(), a);
        CHECK(r.error.empty() && env_of(r, "STRATA_ROUTE_PRIOR") == "<unset>");
        for (const char * bad : {"-1", "17", "abc", "0.5x", "nan"}) {
            a[5] = bad;
            r = route_engine(q38(), a);
            CHECK(!r.error.empty() && r.error.find("--cache-bias") != std::string::npos);
        }
        CHECK(env_of(route_engine(q38(), prompit_line), "STRATA_ROUTE_PRIOR") == "<unset>");
        // strata-poly's own models get the flag as it is (nothing is routed)
        RouteFacts p = q38();
        p.arch = "qwen35moe";
        a[5] = "0.5";
        r = route_engine(p, a);
        CHECK(!r.routed && r.args == a && r.env.empty());
    }
    // 3d. a projector given to the front end starts `strata` with --vision (16 November 2026); none, none; a model
    //     strata-poly runs keeps its options as they are
    {
        RouteFacts v = q38();
        v.vision = true;
        Route r = route_engine(v, prompit_line);
        CHECK(r.error.empty() && r.routed && std::count(r.args.begin(), r.args.end(), std::string("--vision")) == 1);
        CHECK(note_has(r, "--vision"));
        r = route_engine(q38(), prompit_line);
        CHECK(!has(r.args, "--vision") && !note_has(r, "--vision"));
        v.arch = "qwen35moe";
        r = route_engine(v, prompit_line);
        CHECK(!r.routed && r.args == prompit_line);
    }
    // 3e. experts read from the disk: a prompt chunk under 16,384 tokens reads only the experts its tokens use
    //     (STRATA_PREFILL_STREAM_MIN, 17 November 2026); experts in RAM keep strata's own 1,024; a value already in the
    //     environment (even empty) is kept and said; a model strata-poly runs is untouched
    {
        Route r = route_engine(q38(), prompit_line);
        CHECK(r.error.empty() && env_of(r, "STRATA_PREFILL_STREAM_MIN") == "16384");
        CHECK(note_has(r, "STRATA_PREFILL_STREAM_MIN=16384") && note_has(r, "read from the disk"));
        RouteFacts ram = q38();
        ram.mmap_experts = false;
        r = route_engine(ram, prompit_line);
        CHECK(r.error.empty() && env_of(r, "STRATA_PREFILL_STREAM_MIN") == "<unset>" && !note_has(r, "STREAM_MIN"));
        for (const char * given : {"8192", ""}) {
            RouteFacts s = q38();
            s.stream_min_set = true;
            s.stream_min_env = given;
            r = route_engine(s, prompit_line);
            CHECK(r.error.empty() && env_of(r, "STRATA_PREFILL_STREAM_MIN") == "<unset>");
            CHECK(note_has(r, std::string("STRATA_PREFILL_STREAM_MIN=") + given + ": as set"));
        }
        RouteFacts p = q38();
        p.arch = "qwen35moe";
        r = route_engine(p, prompit_line);
        CHECK(!r.routed && r.env.empty() && !note_has(r, "STREAM_MIN"));
    }
    // 3f. experts read from the disk on Linux: the prompt's expert reads unbuffered (STRATA_PROMPT_DIRECT=1) with a
    //     2 GiB RAM budget, which strata honours them in (21 November 2026); not on another system, not with the
    //     experts in RAM; a STRATA_PROMPT_DIRECT already in the environment (even empty) is kept and said, and then no
    //     budget is asked for; a model strata-poly runs is untouched
    {
        const auto count_of = [](const Route & x, const std::string & a) { return std::count(x.args.begin(), x.args.end(), a); };
        const auto value_after = [](const Route & x, const std::string & a) {
            const auto it = std::find(x.args.begin(), x.args.end(), a);
            return it != x.args.end() && it + 1 != x.args.end() ? *(it + 1) : std::string("<none>");
        };
        RouteFacts lin = q38();
        lin.linux_host = true;
        Route r = route_engine(lin, prompit_line);
        CHECK(r.error.empty() && r.routed);
        CHECK(count_of(r, "--resident-budget-gib") == 1 && value_after(r, "--resident-budget-gib") == "2");
        CHECK(env_of(r, "STRATA_PROMPT_DIRECT") == "1");
        // with the unbuffered reads, chunks from 5,120 tokens stream every expert (22 November 2026), and fused-capable
        // GPUs get STRATA_PREFILL_STREAM_MIN_AUTO=1 to opt into 1,024 unless the operator set STRATA_PREFILL_STREAM_MIN
        CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN") == "5120" && env_of(r, "STRATA_ROUTE_TAIL_SKIP") == "4");
        CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN_AUTO") == "1");
        CHECK(note_has(r, "STRATA_PREFILL_STREAM_MIN=5120") && !note_has(r, "16384"));
        CHECK(r.env.size() == 4);
        CHECK(note_has(r, "unbuffered") && note_has(r, "--resident-budget-gib 2") && note_has(r, "STRATA_PROMPT_DIRECT=1"));
        // everything else on the line is as on any other system (case 3's line, with the budget after --mmap-experts)
        const Route other = route_engine(q38(), prompit_line);
        std::vector<std::string> without = r.args;
        const auto at = std::find(without.begin(), without.end(), "--resident-budget-gib");
        CHECK(at != without.end() && at != without.begin() && *(at - 1) == "--mmap-experts");
        if (at != without.end() && at + 1 != without.end()) {
            without.erase(at, at + 2);
        }
        CHECK(without == other.args);
        // neither Linux nor Windows: nothing of it, and the routed reads' 16,384
        CHECK(count_of(other, "--resident-budget-gib") == 0 && env_of(other, "STRATA_PROMPT_DIRECT") == "<unset>");
        CHECK(!note_has(other, "unbuffered"));
        CHECK(env_of(other, "STRATA_PREFILL_STREAM_MIN") == "16384" && !note_has(other, "5120"));
        // the operator's STRATA_PREFILL_STREAM_MIN on Linux: kept, said against this front end's 5120
        {
            RouteFacts s = lin;
            s.stream_min_set = true;
            s.stream_min_env = "8192";
            const Route k = route_engine(s, prompit_line);
            CHECK(k.error.empty() && env_of(k, "STRATA_PREFILL_STREAM_MIN") == "<unset>" &&
                  env_of(k, "STRATA_PREFILL_STREAM_MIN_AUTO") == "<unset>" && env_of(k, "STRATA_PROMPT_DIRECT") == "1");
            CHECK(note_has(k, "STRATA_PREFILL_STREAM_MIN=8192: as set (kept in place of 5120"));
        }
        // the experts in RAM: nothing of it
        RouteFacts ram = lin;
        ram.mmap_experts = false;
        r = route_engine(ram, prompit_line);
        CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 0 && env_of(r, "STRATA_PROMPT_DIRECT") == "<unset>");
        CHECK(!note_has(r, "unbuffered") && !note_has(r, "PROMPT_DIRECT"));
        CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN") == "<unset>");
        // the operator's own value, kept: no budget asked for, said once
        for (const char * given : {"0", "1", ""}) {
            RouteFacts s = lin;
            s.prompt_direct_set = true;
            s.prompt_direct_env = given;
            r = route_engine(s, prompit_line);
            CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 0);
            CHECK(env_of(r, "STRATA_PROMPT_DIRECT") == "<unset>");   // main.cpp keeps what is set; nothing to add
            CHECK(note_has(r, std::string("STRATA_PROMPT_DIRECT=") + given + ": as set"));
            // the read mode is the operator's: the routed reads' 16,384, as on any other system
            CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN") == "16384");
        }
        // a model strata-poly runs: untouched on Linux too
        RouteFacts p = lin;
        p.arch = "qwen35moe";
        r = route_engine(p, prompit_line);
        CHECK(!r.routed && r.args == prompit_line && r.env.empty() && r.notes.empty());
    }
    // 3g. experts read from the disk on Windows: the 2 GiB RAM budget alone, which turns on strata's unbuffered file
    //     tier there (22 November 2026); no STRATA_PROMPT_DIRECT (strata reads it on Linux only) and the routed reads'
    //     16,384; not with the experts in RAM; a STRATA_PROMPT_DIRECT already in the environment (even empty) is kept
    //     and said, and then no budget is asked for; a model strata-poly runs is untouched
    {
        const auto count_of = [](const Route & x, const std::string & a) { return std::count(x.args.begin(), x.args.end(), a); };
        const auto value_after = [](const Route & x, const std::string & a) {
            const auto it = std::find(x.args.begin(), x.args.end(), a);
            return it != x.args.end() && it + 1 != x.args.end() ? *(it + 1) : std::string("<none>");
        };
        RouteFacts win = q38();
        win.windows_host = true;
        Route r = route_engine(win, prompit_line);
        CHECK(r.error.empty() && r.routed);
        CHECK(count_of(r, "--resident-budget-gib") == 1 && value_after(r, "--resident-budget-gib") == "2");
        CHECK(env_of(r, "STRATA_PROMPT_DIRECT") == "<unset>");
        CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN") == "16384" && env_of(r, "STRATA_ROUTE_TAIL_SKIP") == "4");
        CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN_AUTO") == "1");
        CHECK(r.env.size() == 3 && !note_has(r, "5120"));
        CHECK(note_has(r, "unbuffered") && note_has(r, "--resident-budget-gib 2") && !note_has(r, "PROMPT_DIRECT=1"));
        // everything else on the line is as on any other system (the budget after --mmap-experts)
        const Route other = route_engine(q38(), prompit_line);
        std::vector<std::string> without = r.args;
        const auto at = std::find(without.begin(), without.end(), "--resident-budget-gib");
        CHECK(at != without.end() && at != without.begin() && *(at - 1) == "--mmap-experts");
        if (at != without.end() && at + 1 != without.end()) {
            without.erase(at, at + 2);
        }
        CHECK(without == other.args);
        // both facts at once (never from main.cpp): Linux's way, once
        RouteFacts both = win;
        both.linux_host = true;
        r = route_engine(both, prompit_line);
        CHECK(count_of(r, "--resident-budget-gib") == 1 && env_of(r, "STRATA_PROMPT_DIRECT") == "1");
        // the experts in RAM: nothing of it
        RouteFacts ram = win;
        ram.mmap_experts = false;
        r = route_engine(ram, prompit_line);
        CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 0 && !note_has(r, "unbuffered"));
        CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN") == "<unset>");
        // the operator's STRATA_PROMPT_DIRECT, kept: no budget asked for, said once
        for (const char * given : {"0", "1", ""}) {
            RouteFacts s = win;
            s.prompt_direct_set = true;
            s.prompt_direct_env = given;
            r = route_engine(s, prompit_line);
            CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 0 && !note_has(r, "unbuffered"));
            CHECK(env_of(r, "STRATA_PROMPT_DIRECT") == "<unset>");
            CHECK(note_has(r, std::string("STRATA_PROMPT_DIRECT=") + given + ": as set"));
            CHECK(env_of(r, "STRATA_PREFILL_STREAM_MIN") == "16384");
        }
        // a model strata-poly runs: untouched on Windows too
        RouteFacts p = win;
        p.arch = "qwen35moe";
        r = route_engine(p, prompit_line);
        CHECK(!r.routed && r.args == prompit_line && r.env.empty() && r.notes.empty());
    }
    // 3h. a size in the options (--resident-budget-gib N, PROMPIT's RAM CACHE, 23 November 2026): asked for in place of
    //     2 where the experts come from the disk, on Linux with the unbuffered reads and on Windows alone; 0 asks for none
    //     and leaves the reads to the file cache (no STRATA_PROMPT_DIRECT, 16384); beside the operator's
    //     STRATA_PROMPT_DIRECT a size is still asked for; with the experts in RAM, or on another system, it is not
    //     passed and that is said; a value outside 0-1024, or not plain digits, is refused
    {
        const auto count_of = [](const Route & x, const std::string & a) { return std::count(x.args.begin(), x.args.end(), a); };
        const auto value_after = [](const Route & x, const std::string & a) {
            const auto it = std::find(x.args.begin(), x.args.end(), a);
            return it != x.args.end() && it + 1 != x.args.end() ? *(it + 1) : std::string("<none>");
        };
        const auto with = [](const std::string & n) {
            std::vector<std::string> a = prompit_line;
            a.insert(a.end(), {"--resident-budget-gib", n});
            return a;
        };
        RouteFacts lin = q38();
        lin.linux_host = true;
        RouteFacts win = q38();
        win.windows_host = true;
        // Linux, 4 and 6: the size in place of 2, the unbuffered reads, 5120; the line otherwise the default's
        for (const char * n : {"4", "6", "0.5"}) {
            const Route r = route_engine(lin, with(n));
            CHECK(r.error.empty() && r.routed);
            CHECK(count_of(r, "--resident-budget-gib") == 1 && value_after(r, "--resident-budget-gib") == n);
            CHECK(env_of(r, "STRATA_PROMPT_DIRECT") == "1" && env_of(r, "STRATA_PREFILL_STREAM_MIN") == "5120");
            CHECK(note_has(r, std::string("--resident-budget-gib ") + n + ", as given"));
            CHECK(note_has(r, std::string("up to ") + n + " GiB"));
            std::vector<std::string> a = r.args;
            const auto at = std::find(a.begin(), a.end(), "--resident-budget-gib");
            if (at != a.end() && at + 1 != a.end()) {
                *(at + 1) = "2";
            }
            CHECK(a == route_engine(lin, prompit_line).args);
            CHECK(r.env == route_engine(lin, prompit_line).env);
        }
        // 2 given is the default's line, said as given
        {
            const Route r = route_engine(lin, with("2"));
            CHECK(r.args == route_engine(lin, prompit_line).args && note_has(r, "--resident-budget-gib 2, as given"));
        }
        // Linux, 0: none asked for, no unbuffered reads, the routed reads' 16,384, said
        for (const char * n : {"0", "0.0"}) {
            const Route r = route_engine(lin, with(n));
            CHECK(r.error.empty() && r.routed && count_of(r, "--resident-budget-gib") == 0);
            CHECK(env_of(r, "STRATA_PROMPT_DIRECT") == "<unset>" && env_of(r, "STRATA_PREFILL_STREAM_MIN") == "16384");
            CHECK(!note_has(r, "unbuffered") && !note_has(r, "5120"));
            CHECK(note_has(r, std::string("--resident-budget-gib ") + n + ": no RAM budget is asked for"));
            CHECK(r.args == route_engine(q38(), prompit_line).args);   // the line of a system with no budget at all
        }
        // Windows, 4: the size alone; 0: none
        {
            Route r = route_engine(win, with("4"));
            CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 1 && value_after(r, "--resident-budget-gib") == "4");
            CHECK(env_of(r, "STRATA_PROMPT_DIRECT") == "<unset>" && env_of(r, "STRATA_PREFILL_STREAM_MIN") == "16384");
            CHECK(note_has(r, "--resident-budget-gib 4, as given") && note_has(r, "set STRATA_PROMPT_DIRECT to choose otherwise"));
            r = route_engine(win, with("0"));
            CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 0 && !note_has(r, "unbuffered"));
            CHECK(note_has(r, "--resident-budget-gib 0: no RAM budget is asked for"));
            CHECK(r.args == route_engine(q38(), prompit_line).args);
        }
        // beside the operator's STRATA_PROMPT_DIRECT: the read mode stays theirs (nothing set, 16,384), the size is asked
        // for; 0 asks for none
        for (RouteFacts s : {lin, win}) {
            s.prompt_direct_set = true;
            s.prompt_direct_env = "1";
            Route r = route_engine(s, with("4"));
            CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 1 && value_after(r, "--resident-budget-gib") == "4");
            CHECK(env_of(r, "STRATA_PROMPT_DIRECT") == "<unset>" && env_of(r, "STRATA_PREFILL_STREAM_MIN") == "16384");
            CHECK(note_has(r, "STRATA_PROMPT_DIRECT=1: as set; ") && note_has(r, "--resident-budget-gib 4, as given"));
            CHECK(!note_has(r, "set STRATA_PROMPT_DIRECT to choose otherwise"));
            r = route_engine(s, with("0"));
            CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 0);
            CHECK(note_has(r, "--resident-budget-gib 0: no RAM budget is asked for"));
        }
        // the experts in RAM: not passed, said; another system: not passed, said
        for (RouteFacts s : {lin, win}) {
            s.mmap_experts = false;
            const Route r = route_engine(s, with("4"));
            CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 0 && env_of(r, "STRATA_PROMPT_DIRECT") == "<unset>");
            CHECK(note_has(r, "--resident-budget-gib 4: not passed, since the experts fit in RAM"));
            CHECK(r.args == route_engine(s, prompit_line).args && r.env == route_engine(s, prompit_line).env);
        }
        {
            const Route r = route_engine(q38(), with("4"));
            CHECK(r.error.empty() && count_of(r, "--resident-budget-gib") == 0);
            CHECK(note_has(r, "--resident-budget-gib 4: not passed (this front end asks strata for a RAM budget on Linux and Windows only)"));
        }
        // refused: past 1024, below 0, not plain digits; each in route_engine's words, and in --plan
        for (const char * n : {"1025", "-1", "abc", "1e3", "0x4", " 4", "4 ", ".", "inf", "nan", "4..1", "1024.5"}) {
            const Route r = route_engine(lin, with(n));
            CHECK(r.error == std::string("--resident-budget-gib ") + n + ": a number of GiB from 0 (no RAM budget) to 1024");
        }
        CHECK(route_engine(lin, with("1024")).error.empty() && route_engine(lin, with("0.25")).error.empty());
        // a model strata-poly runs: the options as given (PROMPIT passes it only for a model strata runs)
        RouteFacts p = lin;
        p.arch = "qwen35moe";
        const Route r = route_engine(p, with("4"));
        CHECK(!r.routed && r.args == with("4") && r.env.empty() && r.notes.empty());
    }
    // 4. --kv
    {
        std::vector<std::string> a = {"--max-context", "4096", "--model", "/m/x.gguf", "--kv", "q8_0"};
        Route r = route_engine(q38(), a);
        CHECK(r.error.empty() && has(r.args, "int8") && !has(r.args, "q8_0") && note_has(r, "--kv q8_0 is strata's --kv int8"));
        a[5] = "fp16";
        r = route_engine(q38(), a);
        CHECK(r.error.empty() && has(r.args, "fp16") && !has(r.args, "int8"));
        // q4_0 (and its short name) and k8v4 are strata's own: passed as its --kv, each said
        const auto kv_of = [](const Route & x) {
            const auto it = std::find(x.args.begin(), x.args.end(), "--kv");
            return it != x.args.end() && it + 1 != x.args.end() ? *(it + 1) : std::string("<none>");
        };
        a[5] = "q4_0";
        r = route_engine(q38(), a);
        CHECK(r.error.empty() && kv_of(r) == "q4_0" && note_has(r, "--kv q4_0: strata keeps keys and values"));
        CHECK(std::count(r.args.begin(), r.args.end(), "--kv") == 1);
        a[5] = "q4";
        r = route_engine(q38(), a);
        CHECK(r.error.empty() && kv_of(r) == "q4_0" && note_has(r, "--kv q4 is strata's --kv q4_0"));
        a[5] = "k8v4";
        r = route_engine(q38(), a);
        CHECK(r.error.empty() && kv_of(r) == "k8v4" && note_has(r, "one scale per 64 values"));
        // anything else is still refused, naming what strata keeps
        for (const char * bad : {"q4_1", "int8k", "q8_0/q4_0", "Q4_0"}) {
            a[5] = bad;
            r = route_engine(q38(), a);
            CHECK(!r.error.empty() && r.error.find("q4_0 or k8v4") != std::string::npos);
        }
    }
    // 5. no strata beside it
    {
        RouteFacts f = q38();
        f.sibling_strata.clear();
        const Route r = route_engine(f, prompit_line);
        CHECK(!r.error.empty() && r.error.find("/e/run") != std::string::npos && r.error.find("qwen4exp") != std::string::npos);
    }
    // 6. the experts in RAM; not Linux
    {
        RouteFacts f = q38();
        f.mmap_experts = false;
        Route r = route_engine(f, prompit_line);
        CHECK(!has(r.args, "--mmap-experts") && env_of(r, "STRATA_IO_PREFETCH") == "<unset>");
        f = q38();
        r = route_engine(f, prompit_line);
        CHECK(has(r.args, "--mmap-experts") && env_of(r, "STRATA_IO_PREFETCH") == "<unset>");
    }
    // 7. guessing
    {
        const std::vector<std::string> a = {"--max-context", "4096", "--model", "/m/x.gguf", "--lookup", "3",
                                            "--draft-model", "/m/mtp.gguf"};
        const Route r = route_engine(q38(), a);
        CHECK(r.error.empty() && !has(r.args, "--suffix-draft") && !has(r.args, "/m/mtp.gguf") && !has(r.args, "--mtp"));
        CHECK(note_has(r, "--lookup 3") && note_has(r, "--draft-model /m/mtp.gguf"));
        // a flag last, with no value after it; --no-draft alone (strata-poly: no MTP, repeats kept) keeps strata's
        // repeats, and only --lookup 0 turns them off
        const Route e = route_engine(q38(), {"--max-context", "4096", "--no-draft"});
        CHECK(e.error.empty() && !has(e.args, "--suffix-draft") && note_has(e, "--no-draft"));
        const Route p = route_engine(q38(), {"--max-context", "4096", "--lookup", "0"});
        CHECK(p.error.empty() && has(p.args, "--suffix-draft"));
    }
    // 10. the MTP draft layer
    {
        RouteFacts f = q38();
        f.mtp_dir = "/c/pro-strata/mtp/mtp-Qwen3.8-0a1b2c3d";
        const std::vector<std::string> a = {"--max-context", "32768", "--model", "/m/x.gguf", "--draft-model", "/m/mtp.gguf",
                                            "--vram-reserve-mib", "1024"};
        const Route r = route_engine(f, a);
        const auto at = std::find(r.args.begin(), r.args.end(), "--mtp");
        CHECK(r.error.empty() && at != r.args.end() && at + 1 != r.args.end() && *(at + 1) == f.mtp_dir);
        const auto hn = std::find(r.args.begin(), r.args.end(), "--mtp-hnorm");
        CHECK(hn != r.args.end() && hn + 1 != r.args.end() && *(hn + 1) == "stream");
        CHECK(!has(r.args, "/m/mtp.gguf") && !has(r.args, "--draft-model") && note_has(r, "strata's MTP draft layer"));
        CHECK(has(r.args, "--spec") && !has(r.args, "--suffix-draft"));   // repeats stay on beside it
        // the verify window: 3 and --spec-min-p 0.5 with the draft layer, 2 and no --spec-min-p without it
        const auto after = [](const std::vector<std::string> & v, const char * flag) {
            const auto it = std::find(v.begin(), v.end(), flag);
            return it != v.end() && it + 1 != v.end() ? *(it + 1) : std::string("(none)");
        };
        CHECK(after(r.args, "--spec") == "3" && after(r.args, "--spec-min-p") == "0.5");
        CHECK(std::count(r.args.begin(), r.args.end(), "--spec") == 1);
        // --no-draft turns it off, before or after --draft-model
        std::vector<std::string> off = a;
        off.push_back("--no-draft");
        const Route o1 = route_engine(f, off);
        CHECK(o1.error.empty() && !has(o1.args, "--mtp") && !has(o1.args, "--mtp-hnorm") && note_has(o1, "--no-draft turns"));
        off = a;
        off.insert(off.begin(), "--no-draft");
        const Route o2 = route_engine(f, off);
        CHECK(o2.error.empty() && !has(o2.args, "--mtp") && note_has(o2, "--no-draft turns"));
        // no --draft-model: no draft layer, whatever the facts hold
        const Route n = route_engine(f, {"--max-context", "4096"});
        CHECK(n.error.empty() && !has(n.args, "--mtp"));
        // a file not used: why, and no --mtp
        RouteFacts w = q38();
        w.mtp_why = "/m/mtp.gguf is not a draft layer for this model";
        const Route nw = route_engine(w, a);
        CHECK(nw.error.empty() && !has(nw.args, "--mtp") && note_has(nw, "not a draft layer for this model") &&
              note_has(nw, "repeats only"));
        // PROMPIT's line (DECODING Plain: --no-draft --lookup 0) has none
        const Route pl = route_engine(f, prompit_line);
        CHECK(pl.error.empty() && !has(pl.args, "--mtp"));
        for (const Route * x : {&o1, &o2, &n, &nw, &pl}) {
            CHECK(after(x->args, "--spec") == "2" && !has(x->args, "--spec-min-p"));
        }
    }
    // 8, 9: files, in a scratch folder
#ifdef _WIN32
    const std::u8string tmp_dir = (std::filesystem::temp_directory_path() / "pro-strata-route-test").u8string();
    const std::string dir = argc > 1 ? std::string(argv[1]) : std::string(tmp_dir.begin(), tmp_dir.end());
    std::error_code mkdir_ec;
    std::filesystem::create_directories(u8_path(dir), mkdir_ec);
#else
    const std::string dir = argc > 1 ? argv[1] : "/tmp/pro-strata-route-test";
    ::mkdir(dir.c_str(), 0755);
#endif
    {
        const std::vector<ShardStamp> s = {{"a-00001-of-00002.gguf", 10, 7}, {"a-00002-of-00002.gguf", 20, 8}};
        const std::string t = stamp_text(s);
        CHECK(t == "pro-strata pack source v1\nshard a-00001-of-00002.gguf 10 7\nshard a-00002-of-00002.gguf 20 8\n");
        std::remove((dir + "/pack-source.txt").c_str());
        std::remove((dir + "/native_experts.txt").c_str());
        std::string err;
        CHECK(!pack_ready(dir, s));
        CHECK(write_file_atomic(dir + "/pack-source.txt", t, err));
        CHECK(!pack_ready(dir, s));                                   // no last file yet
        CHECK(write_file_atomic(dir + "/native_experts.txt", "", err));
        CHECK(!pack_ready(dir, s));                                   // an empty one is not a pack
        CHECK(write_file_atomic(dir + "/native_experts.txt", "# x\n0 1 2\n", err));
        CHECK(pack_ready(dir, s));
        std::vector<ShardStamp> moved = s;
        moved[1].size = 21;                                           // a shard replaced: made again
        CHECK(!pack_ready(dir, moved));
        moved = s;
        moved[0].mtime_ns = 9;
        CHECK(!pack_ready(dir, moved));
        CHECK(!pack_ready(dir, {s[0]}));                              // a shard fewer
        // 10. the draft layer's files: ready only with dense.txt (strata-mtp's last) and this file's stamp
        const std::vector<ShardStamp> m = {{"mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", 2786204800ULL, 5}};
        std::remove((dir + "/mtp-source.txt").c_str());
        std::remove((dir + "/dense.txt").c_str());
        CHECK(!mtp_ready(dir, m));
        CHECK(write_file_atomic(dir + "/mtp-source.txt", stamp_text(m), err));
        CHECK(!mtp_ready(dir, m));                                    // no dense.txt yet
        CHECK(write_file_atomic(dir + "/dense.txt", "fc_embedding.weight q8_0 2560 2560 0 6963200\n", err));
        CHECK(mtp_ready(dir, m));
        std::vector<ShardStamp> m2 = m;
        m2[0].mtime_ns = 6;                                           // the file replaced: made again
        CHECK(!mtp_ready(dir, m2));
        CHECK(!pack_ready(dir, m));                                   // and a draft layer is not a pack
    }
    {
        std::string err;
        const std::string p = dir + "/plain.bin";
        CHECK(write_plain_profile(p, 48, 512, err));
        CHECK(profile_fits(p, 48, 512));
        CHECK(!profile_fits(p, 40, 256));
        CHECK(!profile_fits(p, 48, 256));
        CHECK(!profile_fits(dir + "/no-such-profile.bin", 48, 512));
        std::string b;
        CHECK(read_file(p, b));
        const size_t n = 48 * 512;
        CHECK(b.size() == 4 + 20 + n * 4 + n * 4);
        CHECK(b.compare(0, 4, "STRP") == 0);
        uint32_t hdr[5];
        std::memcpy(hdr, b.data() + 4, sizeof hdr);
        CHECK(hdr[0] == 1 && hdr[1] == 48 && hdr[2] == 512 && hdr[3] == n && hdr[4] == n);
        bool pairs_ok = true, table_ok = true;
        std::vector<int> seen(n, 0);
        for (size_t r = 0; r < n; ++r) {
            uint16_t le[2];
            std::memcpy(le, b.data() + 24 + r * 4, 4);
            if (le[0] != r % 48 || le[1] != r / 48) {
                pairs_ok = false;
            }
            int32_t rank;
            std::memcpy(&rank, b.data() + 24 + n * 4 + ((size_t) le[0] * 512 + le[1]) * 4, 4);
            if (rank != (int32_t) r) {
                table_ok = false;
            }
            ++seen[(size_t) le[0] * 512 + le[1]];
        }
        CHECK(pairs_ok);
        CHECK(table_ok);
        CHECK(std::all_of(seen.begin(), seen.end(), [](int c) { return c == 1; }));   // every pair once
        CHECK(write_file_atomic(dir + "/bad.bin", "STRQ" + std::string(20, '\0'), err));
        CHECK(!profile_fits(dir + "/bad.bin", 0, 0));
        CHECK(!write_plain_profile(dir + "/big.bin", 70000, 2, err));
    }
    // 11. --plan (strata_plan)
    {
        RouteFacts f = q38();
        f.pack_dir.clear();   // --plan makes nothing: strata_plan names them itself
        f.profile.clear();
        f.expert_cache.clear();
        std::vector<std::string> line = prompit_line;
        line.insert(line.end(), {"--kv", "fp16", "--cache-bias", "1.5"});
        const std::vector<std::string> want = {"plan: model qwen4exp strata", "plan: kv fp16 int8 q4_0 k8v4",
                                               "plan: kv8 int8", "plan: cache-bias yes",
                                               "plan: batch 8", "plan: batch-mtp yes"};
        CHECK(strata_plan(f, line) == want);
        CHECK(strata_plan(f, prompit_line) == want);   // no --kv: the default is a start's, not the plan's
        // what it lists is what a start passes, each under its own name, and its kv8 is strata's int8
        const auto kv_of = [](const Route & x) {
            const auto it = std::find(x.args.begin(), x.args.end(), "--kv");
            return it != x.args.end() && it + 1 != x.args.end() ? *(it + 1) : std::string("<none>");
        };
        for (const StrataKv & k : kStrataKv) {
            std::vector<std::string> a = prompit_line;
            a.insert(a.end(), {"--kv", k.kv});
            const Route r = route_engine(q38(), a);
            CHECK(r.error.empty() && kv_of(r) == k.kv);
            CHECK(strata_kv(k.kv) == std::string(k.kv));
            if (k.also != nullptr) {
                CHECK(strata_kv(k.also) == std::string(k.kv));
            }
        }
        CHECK(std::string(kStrataKv8) == "int8" && strata_kv("q8_0") == std::string(kStrataKv8));
        CHECK(strata_kv("int8k") == nullptr && strata_kv("q4_1") == nullptr && strata_kv("") == nullptr);
        // a refusal is route_engine's own, on one line after "plan: refuse "
        std::vector<std::string> bad = prompit_line;
        bad.insert(bad.end(), {"--kv", "int8k"});
        std::vector<std::string> got = strata_plan(f, bad);
        CHECK(got.size() == 7 && got[6] == "plan: refuse --kv int8k: strata keeps fp16, int8 (q8_0), q4_0 or k8v4 for this model");
        bad = prompit_line;
        bad.insert(bad.end(), {"--cache-bias", "17"});
        got = strata_plan(f, bad);
        CHECK(got.size() == 7 && got[6] == "plan: refuse --cache-bias 17: a number from 0 (off) to 16");
        // 3h's size: a good one changes no line of the plan, a bad one is refused in route_engine's words
        bad = prompit_line;
        bad.insert(bad.end(), {"--resident-budget-gib", "4"});
        CHECK(strata_plan(f, bad) == want);
        bad.back() = "2000";
        got = strata_plan(f, bad);
        CHECK(got.size() == 7 && got[6] == "plan: refuse --resident-budget-gib 2000: a number of GiB from 0 (no RAM budget) to 1024");
        f.sibling_strata.clear();
        got = strata_plan(f, prompit_line);
        CHECK(got.size() == 7 && got[6].rfind("plan: refuse " + f.model + " is a 'qwen4exp' model, which strata-poly does not run", 0) == 0);
        CHECK(got.size() == 7 && got[6].find("internal") == std::string::npos);
    }
    // 12. Windows names and the file replace
    {
        CHECK(program_name("C:\\e run\\strata-poly.exe", true) == "strata-poly");
        CHECK(dir_name("C:\\e run\\strata-poly.exe", true) == "C:\\e run");
        if (kWin) {   // the route itself, on Windows
            RouteFacts f = q38();
            f.requested = "C:\\e run\\strata-poly.exe";
            f.sibling_strata = "C:\\e run\\strata.exe";
            const Route r = route_engine(f, prompit_line);
            CHECK(r.error.empty() && r.routed && r.engine == "C:\\e run\\strata.exe");
        }
        std::string err, back;
        CHECK(write_file_atomic(dir + "/twice.txt", "first", err));
        CHECK(write_file_atomic(dir + "/twice.txt", "second", err));
        CHECK(read_file(dir + "/twice.txt", back) && back == "second");
    }
    // 13. Qwen4-35B-A3B embedded MTP (in-file nextn_predict_layers without --draft-model)
    {
        auto arg_of = [](const std::vector<std::string> & v, const std::string & flag) -> std::string {
            for (size_t i = 0; i + 1 < v.size(); ++i) {
                if (v[i] == flag) return v[i + 1];
            }
            return {};
        };
        RouteFacts f = q38();
        f.mtp_dir = "/cache/mtp/qwen4-35b";
        f.mtp_embedded = true;
        const std::vector<std::string> q4_line = {"--max-context", "32768", "--model", f.model, "--kv", "q8_0"};
        const Route r = route_engine(f, q4_line);
        CHECK(r.error.empty() && r.routed);
        CHECK(arg_of(r.args, "--mtp") == "/cache/mtp/qwen4-35b");
        CHECK(arg_of(r.args, "--spec") == "3");
        CHECK(arg_of(r.args, "--spec-min-p") == "0.5");
        CHECK(arg_of(r.args, "--mtp-hnorm") == "stream");
        // --no-draft disables embedded MTP
        auto nodraft = q4_line;
        nodraft.push_back("--no-draft");
        const Route r2 = route_engine(f, nodraft);
        CHECK(r2.error.empty() && r2.routed);
        CHECK(arg_of(r2.args, "--mtp").empty());
        CHECK(arg_of(r2.args, "--spec") == "2");
    }
    // 14. concurrent batch options forwarded to strata (--batch / --slots, --batch-mtp, --batch-groups)
    {
        auto arg_of = [](const std::vector<std::string> & v, const std::string & flag) -> std::string {
            for (size_t i = 0; i + 1 < v.size(); ++i) {
                if (v[i] == flag) return v[i + 1];
            }
            return {};
        };
        std::vector<std::string> a = prompit_line;
        a.insert(a.end(), {"--batch", "4", "--batch-mtp", "--batch-groups", "auto"});
        const Route r = route_engine(q38(), a);
        CHECK(r.error.empty() && r.routed);
        CHECK(arg_of(r.args, "--batch") == "4");
        CHECK(has(r.args, "--batch-mtp"));
        CHECK(arg_of(r.args, "--batch-groups") == "auto");
        // zero-loss strata batch env optimizations enabled for --batch >= 2
        CHECK(env_of(r, "STRATA_SLOT_COPY_DIRECT") == "1");
        CHECK(env_of(r, "STRATA_SLOT_COPY_BATCHSYNC") == "1");
        CHECK(env_of(r, "STRATA_SLOT_CKPT_MOVE") == "1");
        CHECK(env_of(r, "STRATA_CKPT_POOL") == "1");
        CHECK(env_of(r, "STRATA_BATCH_ATTN_ROWS") == "1");
        CHECK(env_of(r, "STRATA_BATCH_SELF_COMMIT") == "1");
        // operator STRATA_BATCH_GDN_GROUPS omits STRATA_BATCH_SELF_COMMIT (safety guard)
        {
            RouteFacts gdn = q38();
            gdn.batch_gdn_groups_set = true;
            const Route rg = route_engine(gdn, a);
            CHECK(rg.error.empty() && env_of(rg, "STRATA_BATCH_SELF_COMMIT") == "<unset>");
            CHECK(env_of(rg, "STRATA_SLOT_COPY_DIRECT") == "1");
        }
        // --slots alias works identically
        std::vector<std::string> s = prompit_line;
        s.insert(s.end(), {"--slots", "2"});
        const Route rs = route_engine(q38(), s);
        CHECK(rs.error.empty() && arg_of(rs.args, "--batch") == "2");
        CHECK(env_of(rs, "STRATA_SLOT_COPY_DIRECT") == "1");
        CHECK(env_of(rs, "STRATA_BATCH_SELF_COMMIT") == "1");
        // --batch 1 does not emit multi-slot batch env vars
        {
            std::vector<std::string> b1 = prompit_line;
            b1.insert(b1.end(), {"--batch", "1"});
            const Route r1 = route_engine(q38(), b1);
            CHECK(r1.error.empty() && env_of(r1, "STRATA_SLOT_COPY_DIRECT") == "<unset>");
            CHECK(env_of(r1, "STRATA_BATCH_SELF_COMMIT") == "<unset>");
        }
        // --batch 0 turns batch off cleanly
        std::vector<std::string> z = prompit_line;
        z.insert(z.end(), {"--batch", "0", "--batch-mtp"});
        const Route rz = route_engine(q38(), z);
        CHECK(rz.error.empty() && !has(rz.args, "--batch") && !has(rz.args, "--batch-mtp"));
        CHECK(env_of(rz, "STRATA_SLOT_COPY_DIRECT") == "<unset>");
        CHECK(note_has(rz, "--batch-mtp: ignored"));
        // invalid values refused
        std::vector<std::string> bad = prompit_line;
        bad.insert(bad.end(), {"--batch", "99"});
        CHECK(!route_engine(q38(), bad).error.empty());
        bad = prompit_line;
        bad.insert(bad.end(), {"--batch", "abc"});
        CHECK(!route_engine(q38(), bad).error.empty());
        bad = prompit_line;
        bad.insert(bad.end(), {"--batch", "2", "--batch-groups", "0"});
        CHECK(!route_engine(q38(), bad).error.empty());
    }
    std::printf("route_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
