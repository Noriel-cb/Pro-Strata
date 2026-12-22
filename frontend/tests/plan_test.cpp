// Pro-Strata: `unbiased-strata --plan` as a program, on Linux and Windows. It is run as a child through the Engine
// class (frontend/engine.hpp), which gives its lines and its exit code on both systems; strata-poly and strata are
// frontend/tests/fake_engine.cpp copied under their names, in a folder whose path has a space. No GPU, no real model:
// the models are GGUF headers this test writes.
//
//   plan_test <unbiased-strata> <fake_engine> <scratch folder>
//
// Cases (the exit codes of main.cpp's print_plan: 0 for an answer, 2 when the model cannot be read):
//   a. a qwen4exp model: the front end's own four lines (engine_route.hpp, strata_plan), exit 0, strata-poly not run
//   b. a qwen35moe model: strata-poly's --plan answers (its line relayed) and its exit code is the front end's: 0, and
//      2 when it exits 2 (Linux: exec; Windows: a child whose code is returned)
//   c. a file that is not a GGUF: exit 2
//   d. --engine strata (not strata-poly): exit 2
//   e. no model: exit 2
#include "engine.hpp"
#include "os_rules.hpp"

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

using strata_frontend::Engine;
using strata_frontend::EngineLine;

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

struct Ran {
    std::vector<std::string> lines;   // its stdout
    int code = -1;                    // its exit code, -1 when it did not end
};

// Runs the front end with `args` (after argv[0]) to its end.
static Ran run(const std::string & front, const std::vector<std::string> & args,
               const std::vector<std::pair<std::string, std::string>> & env = {}) {
    Ran r;
    std::vector<std::string> argv = {front};
    argv.insert(argv.end(), args.begin(), args.end());
    Engine e;
    std::string err;
    if (!e.start(front, argv, err, env)) {
        std::fprintf(stderr, "plan_test: cannot start %s: %s\n", front.c_str(), err.c_str());
        return r;
    }
    EngineLine line;
    const int64_t until = Engine::now_ms() + 30000;
    while (Engine::now_ms() < until) {
        if (!e.next_line(line, 100)) continue;
        if (line.kind == EngineLine::EOF_) break;
        r.lines.push_back(line.raw);
    }
    std::string why;
    for (int i = 0; i < 100 && !e.reap_exit(why); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const std::string prefix = "engine exited with code ";
    if (why.rfind(prefix, 0) == 0) {
        r.code = std::atoi(why.c_str() + prefix.size());
    } else {
        std::fprintf(stderr, "plan_test: %s\n", why.empty() ? "the front end did not end" : why.c_str());
    }
    return r;
}

static bool has_line(const Ran & r, const std::string & line) {
    for (const std::string & l : r.lines) {
        if (l == line) {
            return true;
        }
    }
    return false;
}

static std::string u8(const std::filesystem::path & p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

// A GGUF (version 3) with no tensors and one key, general.architecture: all the front end reads for --plan.
static bool write_gguf(const std::filesystem::path & p, const std::string & arch) {
    std::string d = "GGUF";
    const auto u32 = [&d](uint32_t v) { d.append(reinterpret_cast<const char *>(&v), 4); };
    const auto u64 = [&d](uint64_t v) { d.append(reinterpret_cast<const char *>(&v), 8); };
    const auto str = [&](const std::string & s) { u64(s.size()); d += s; };
    u32(3);                              // version
    u64(0);                              // tensors
    u64(1);                              // keys
    str("general.architecture");
    u32(8);                              // GGUF_TYPE_STRING
    str(arch);
    std::FILE * f = strata_frontend::open_file(u8(p), "wb");
    if (f == nullptr) {
        return false;
    }
    const bool ok = std::fwrite(d.data(), 1, d.size(), f) == d.size();
    return std::fclose(f) == 0 && ok;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: plan_test <unbiased-strata> <fake_engine> <scratch folder>\n");
        return 2;
    }
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);   // as the front end does (main.cpp)
#endif
    const std::string front = argv[1];
    const std::filesystem::path fake = std::filesystem::path(std::u8string(argv[2], argv[2] + std::strlen(argv[2])));
    const std::filesystem::path dir =
        std::filesystem::path(std::u8string(argv[3], argv[3] + std::strlen(argv[3]))) / "engines with space";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        std::fprintf(stderr, "plan_test: cannot create %s: %s\n", u8(dir).c_str(), ec.message().c_str());
        return 2;
    }
    const std::filesystem::path poly   = dir / strata_frontend::exe_file("strata-poly");
    const std::filesystem::path strata = dir / strata_frontend::exe_file("strata");
    for (const auto & to : {poly, strata}) {
        std::filesystem::copy_file(fake, to, std::filesystem::copy_options::overwrite_existing, ec);
        if (ec) {
            std::fprintf(stderr, "plan_test: cannot copy %s: %s\n", u8(fake).c_str(), ec.message().c_str());
            return 2;
        }
        std::filesystem::permissions(to, std::filesystem::perms::owner_all, std::filesystem::perm_options::add, ec);
    }
    const std::filesystem::path q4 = dir / "Qwen3.8 test-qwen4exp.gguf", q35 = dir / "qwen35moe test.gguf",
                                bad = dir / "not a model.gguf";
    CHECK(write_gguf(q4, "qwen4exp"));
    CHECK(write_gguf(q35, "qwen35moe"));
    std::FILE * f = strata_frontend::open_file(u8(bad), "wb");
    CHECK(f != nullptr && std::fputs("this is not a GGUF file\n", f) >= 0 && std::fclose(f) == 0);

    // a. qwen4exp: the front end answers, strata-poly is not run
    {
        const Ran r = run(front, {"--engine", u8(poly), "-m", u8(q4), "--plan"});
        const std::vector<std::string> want = {"plan: model qwen4exp strata", "plan: kv fp16 int8 q4_0 k8v4",
                                               "plan: kv8 int8", "plan: cache-bias yes",
                                               "plan: batch 8", "plan: batch-mtp yes"};
        CHECK(r.lines == want);
        CHECK(r.code == 0);
        CHECK(!has_line(r, "plan: model fake strata-poly"));
    }
    // b. qwen35moe: strata-poly's own --plan, its code
    {
        Ran r = run(front, {"--engine", u8(poly), "-m", u8(q35), "--", "--kv", "q8_0", "--plan"});
        CHECK(has_line(r, "plan: model fake strata-poly"));
        CHECK(r.code == 0);
        r = run(front, {"--engine", u8(poly), "-m", u8(q35), "--plan"}, {{"FAKE_PLAN_EXIT", "2"}});
        CHECK(has_line(r, "plan: model fake strata-poly"));
        CHECK(r.code == 2);
        r = run(front, {"--engine", u8(poly), "-m", u8(q35), "--plan"}, {{"FAKE_PLAN_EXIT", "5"}});
        CHECK(r.code == 5);
    }
    // c. not a GGUF
    {
        const Ran r = run(front, {"--engine", u8(poly), "-m", u8(bad), "--plan"});
        CHECK(r.code == 2);
        CHECK(r.lines.empty());
        const Ran missing = run(front, {"--engine", u8(poly), "-m", u8(dir / "no such model.gguf"), "--plan"});
        CHECK(missing.code == 2);
    }
    // d. not strata-poly
    {
        const Ran r = run(front, {"--engine", u8(strata), "-m", u8(q4), "--plan"});
        CHECK(r.code == 2);
        CHECK(r.lines.empty());
    }
    // e. no model
    {
        const Ran r = run(front, {"--engine", u8(poly), "--plan"});
        CHECK(r.code == 2);
    }
    std::printf("plan_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
