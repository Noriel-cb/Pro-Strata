// UnbiasedStrata: the engine adapter against the fake engine (frontend/tests/fake_engine.cpp, a C++ stand-in for
// upstream's Python one, which Pro-Strata does not ship). No GPU, no model. Linux and Windows.
//
//   c++ -std=c++20 -pthread frontend/tests/fake_engine.cpp -o fake_engine
//   c++ -std=c++20 -pthread -I frontend frontend/tests/engine_test.cpp -o engine_test && ./engine_test ./fake_engine
//
// Cases, each the shape of a bug UnbiasedStrata 1 met:
//   1. READY parsed: context and the stop capability
//   2. a request: tokens come back, DONE carries the counts, the adapter is idle afterwards
//   3. cancel: STOP mid-request, the rest is drained to DONE finish=cancel, the next request is clean
//   4. backpressure: a 100k-token burst the caller abandons does not fill the pipe for ever (drain to DONE)
//   5. ERR: a refused request leaves the adapter usable
//   6. the engine dies mid-request: EOF is reported, reap_exit names the exit code
//   7. a DONE whose prompt size does not match is visible to the caller (the context refuses such a reply)
// Pro-Strata's, for the start on both systems (Windows: CreateProcessW, os_win.hpp):
//   8. arguments with spaces, quotes, a trailing backslash and an empty one reach the engine byte for byte
//   9. a variable given in `env` reaches the engine; one already set in this environment keeps its value
//  10. the engine ends with the front end: this program, started as `engine_test --hold <fake>`, starts the fake told
//      to outlive its stdin, and leaves without QUIT; the fake must be gone within 5 s (Linux: PR_SET_PDEATHSIG,
//      Windows: the kill-on-close job)
//  11. PP lines: <done> <total> alone (an older engine) leaves the time and speed unset (-1); with <ms> <tok/s> (and
//      dsv41's 5th number) both are read; a figure that is not a finite number of 0 or more stays unset
#include "engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
// the POSIX calls this test makes, for Windows (_putenv_s also sets the variable for CreateProcessW's children)
static int setenv(const char * k, const char * v, int) { return _putenv_s(k, v); }
static int unsetenv(const char * k) { return _putenv_s(k, ""); }
static int usleep(unsigned us) { ::Sleep(us / 1000); return 0; }
#endif

using strata_frontend::Engine;
using strata_frontend::EngineLine;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

struct Run {
    std::vector<int32_t> tokens;
    std::vector<EngineLine> pp;   // the PP lines, in order
    EngineLine done;
    bool got_done = false, got_err = false, got_eof = false;
    std::string err;
};

// read until DONE/ERR/EOF; `cancel_after` tokens -> send STOP; `abandon_after` tokens -> stop reading tokens into
// the vector (the caller is "gone") but keep draining
static Run run(Engine & e, int cancel_after = -1, int timeout_ms = 5000) {
    Run r;
    EngineLine line;
    const int64_t deadline = Engine::now_ms() + timeout_ms;
    while (Engine::now_ms() < deadline) {
        if (!e.next_line(line, 50)) continue;
        switch (line.kind) {
            case EngineLine::TOKEN:
                r.tokens.push_back(line.token);
                if (cancel_after >= 0 && (int) r.tokens.size() == cancel_after) e.stop();
                break;
            case EngineLine::PP:   r.pp.push_back(line); break;
            case EngineLine::DONE: r.done = line; r.got_done = true; return r;
            case EngineLine::ERR:  r.err = line.message; r.got_err = true; return r;
            case EngineLine::EOF_: r.got_eof = true; return r;
            default: break;
        }
    }
    std::fprintf(stderr, "FAIL: timed out waiting for DONE\n");
    ++failures;
    return r;
}

static bool start(Engine & e, const std::string & script, const std::vector<std::pair<std::string, std::string>> & env) {
    for (auto & kv : env) ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
    std::string err;
    const bool ok = e.start(script, {script}, err) && e.wait_ready(err, 10);
    for (auto & kv : env) ::unsetenv(kv.first.c_str());
    if (!ok) std::fprintf(stderr, "start: %s\n", err.c_str());
    return ok;
}

// The hex the fake engine reports an argument or a variable in.
static std::string hex(const std::string & s) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    for (unsigned char c : s) {
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 15]);
    }
    return out;
}

static std::string info_of(const Engine & e, const std::string & key) {
    const auto it = e.info().find(key);
    return it == e.info().end() ? std::string("<none>") : it->second;
}

// Case 10's process: whether `pid` still runs, and ending it when it does.
static bool process_running(long pid) {
#ifdef _WIN32
    HANDLE h = ::OpenProcess(SYNCHRONIZE, FALSE, (DWORD) pid);
    if (h == nullptr) {
        return false;
    }
    const bool running = ::WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
    ::CloseHandle(h);
    return running;
#else
    if (::kill((pid_t) pid, 0) != 0) {
        return false;
    }
#if defined(__linux__)
    // a killed process nobody has reaped yet is a zombie: it no longer runs
    std::FILE * f = std::fopen(("/proc/" + std::to_string(pid) + "/stat").c_str(), "r");
    if (f != nullptr) {
        char buf[512] = {0};
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        std::fclose(f);
        const char * close_paren = std::strrchr(buf, ')');
        if (n > 0 && close_paren != nullptr && close_paren[1] == ' ' && close_paren[2] == 'Z') {
            return false;
        }
    }
#endif
    return true;
#endif
}

static void end_process(long pid) {
#ifdef _WIN32
    HANDLE h = ::OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD) pid);
    if (h != nullptr) {
        ::TerminateProcess(h, 1);
        ::CloseHandle(h);
    }
#else
    if (pid > 0) {
        ::kill((pid_t) pid, SIGKILL);
    }
#endif
}

// `engine_test --hold <fake>`: starts the fake told to outlive its stdin, says its pid, and on any line from stdin
// leaves at once (no QUIT, no destructor), as a front end that is killed does.
static int hold(const std::string & fake) {
    Engine e;
    std::string err;
    if (!e.start(fake, {fake}, err, {{"FAKE_IGNORE_EOF", "1"}}) || !e.wait_ready(err, 10)) {
        std::fprintf(stderr, "hold: %s\n", err.c_str());
        return 1;
    }
    std::printf("HOLD %s\n", info_of(e, "pid").c_str());
    std::fflush(stdout);
    std::string line;
    std::getline(std::cin, line);
    std::_Exit(0);
}

int main(int argc, char ** argv) {
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);   // as the front end does (main.cpp): a QUIT to an engine already gone is not fatal
#endif
    if (argc == 3 && std::string(argv[1]) == "--hold") {
        return hold(argv[2]);
    }
    if (argc < 2) { std::fprintf(stderr, "usage: engine_test <fake_engine>\n"); return 2; }
    const std::string script = argv[1];
    int cases = 0;

    // 1 + 2: READY, one request echoing the prompt
    {
        cases += 2;
        Engine e;
        CHECK(start(e, script, {{"FAKE_CONTEXT", "2048"}}));
        CHECK(e.ready());
        CHECK(e.max_context() == 2048);
        CHECK(e.can_stop());
        CHECK(e.info().count("engine") && e.info().at("engine") == "fake");
        CHECK(e.send_request("GEN 10 temperature=0.6", {5, 6, 7}));
        CHECK(e.busy());
        Run r = run(e);
        CHECK(r.got_done);
        CHECK((r.tokens == std::vector<int32_t>{5, 6, 7}));
        CHECK(r.done.produced == 3 && r.done.prompt_n == 3 && r.done.finish == "stop");
        CHECK(!e.busy());
        // max_new caps it
        CHECK(e.send_request("GEN 2", {1, 2, 3, 4}));
        r = run(e);
        CHECK(r.got_done && r.tokens.size() == 2 && r.done.finish == "length");
        e.quit();
        CHECK(!e.alive());
    }

    // 3: cancel mid-request, then a clean next request
    {
        ++cases;
        Engine e;
        CHECK(start(e, script, {{"FAKE_N_TOKENS", "1000"}, {"FAKE_DELAY_MS", "2"}}));
        CHECK(e.send_request("GEN 1000", {1}));
        Run r = run(e, /* cancel_after */ 5);
        CHECK(r.got_done);
        CHECK(r.done.finish == "cancel");
        CHECK(r.tokens.size() < 1000);
        CHECK(e.send_request("GEN 3", {9}));
        r = run(e);
        CHECK(r.got_done && r.done.finish == "length" && r.tokens.size() == 3);
        e.quit();
    }

    // 4: a burst the caller abandons; the pipe would hold ~64 KB, the burst is ~700 KB
    {
        ++cases;
        Engine e;
        CHECK(start(e, script, {{"FAKE_N_TOKENS", "100000"}}));
        CHECK(e.send_request("GEN 100000", {1}));
        Run r = run(e, /* cancel_after */ 1, /* timeout */ 30000);
        CHECK(r.got_done);
        // FAKE_N_TOKENS still applies, so the reply is one token of id 100 cut by max_new; what matters is
        // that nothing of the abandoned burst leaks into it
        CHECK(e.send_request("GEN 1", {2}));
        r = run(e);
        CHECK(r.got_done && r.tokens.size() == 1 && r.done.finish == "length");
        e.quit();
    }

    // 5: ERR leaves the adapter usable
    {
        ++cases;
        Engine e;
        CHECK(start(e, script, {{"FAKE_ERR", "prompt too long"}}));
        CHECK(e.send_request("GEN 1", {1}));
        Run r = run(e);
        CHECK(r.got_err && r.err == "prompt too long");
        CHECK(!e.busy());
        CHECK(e.alive());
        e.quit();
    }

    // 6: the engine dies mid-request
    {
        ++cases;
        Engine e;
        CHECK(start(e, script, {{"FAKE_N_TOKENS", "50"}, {"FAKE_DIE_AFTER", "3"}}));
        CHECK(e.send_request("GEN 50", {1}));
        Run r = run(e);
        CHECK(r.got_eof);
        CHECK(r.tokens.size() == 3);
        std::string why;
        for (int i = 0; i < 50 && !e.reap_exit(why); ++i) ::usleep(10 * 1000);
        CHECK(why == "engine exited with code 3");
        CHECK(!e.alive());
    }

    // 7: prompt size mismatch is visible
    {
        ++cases;
        Engine e;
        CHECK(start(e, script, {{"FAKE_PROMPT_N", "99"}}));
        CHECK(e.send_request("GEN 5", {1, 2}));
        Run r = run(e);
        CHECK(r.got_done && r.done.prompt_n == 99);
        e.quit();
    }

    // 8: arguments reach the engine byte for byte (Windows: the quoting of os_rules.hpp, win_command_line)
    {
        ++cases;
        const std::vector<std::string> args = {script, "C:\\dir with space\\m.gguf", "a\"b", "tail\\", "", "--kv", "q8_0"};
        Engine e;
        std::string err;
        CHECK(e.start(script, args, err) && e.wait_ready(err, 10));
        CHECK(info_of(e, "argc") == std::to_string(args.size()));
        for (size_t i = 1; i < args.size(); ++i) {
            CHECK(info_of(e, "arg" + std::to_string(i)) == hex(args[i]));
        }
        e.quit();
    }

    // 9: the environment: given variables added, one already set kept (setenv(k, v, 0); Windows: env_merge)
    {
        ++cases;
        ::unsetenv("PRO_STRATA_TEST_NEW");
        ::setenv("PRO_STRATA_TEST_SET", "outer value", 1);
        ::setenv("FAKE_SHOW_ENV", "PRO_STRATA_TEST_NEW,PRO_STRATA_TEST_SET", 1);
        Engine e;
        std::string err;
        CHECK(e.start(script, {script}, err, {{"PRO_STRATA_TEST_NEW", "inner 1"}, {"PRO_STRATA_TEST_SET", "inner 2"}}) &&
              e.wait_ready(err, 10));
        CHECK(info_of(e, "env_PRO_STRATA_TEST_NEW") == hex("inner 1"));
        CHECK(info_of(e, "env_PRO_STRATA_TEST_SET") == hex("outer value"));
        e.quit();
        ::unsetenv("PRO_STRATA_TEST_SET");
        ::unsetenv("FAKE_SHOW_ENV");
        CHECK(std::getenv("PRO_STRATA_TEST_NEW") == nullptr);   // the front end's own environment is not changed
    }

    // 10: the engine ends with the front end
    {
        ++cases;
        const std::string self = argv[0];
        Engine h;
        std::string err;
        CHECK(h.start(self, {self, "--hold", script}, err));
        long fake_pid = -1;
        EngineLine line;
        const int64_t until = Engine::now_ms() + 10000;
        while (fake_pid < 0 && Engine::now_ms() < until) {
            if (!h.next_line(line, 100)) continue;
            if (line.kind == EngineLine::EOF_) break;
            if (line.raw.rfind("HOLD ", 0) == 0) fake_pid = std::atol(line.raw.c_str() + 5);
        }
        CHECK(fake_pid > 0);
        if (fake_pid > 0) {
            CHECK(process_running(fake_pid));
            CHECK(h.stop());   // any line: the holder leaves without QUIT
            bool gone = false;
            for (int i = 0; i < 50 && !gone; ++i) {
                gone = !process_running(fake_pid);
                if (!gone) ::usleep(100 * 1000);
            }
            CHECK(gone);
            if (!gone) {
                end_process(fake_pid);   // a failing run leaves nothing behind
            }
        }
        h.quit();
    }

    // 11: PP lines with 2, 4 and 5 numbers, and figures that are not finite numbers of 0 or more, through the adapter
    {
        ++cases;
        Engine e;
        CHECK(start(e, script, {{"FAKE_PP", "PP 3 10;PP 6 10 250 40.0;PP 8 10 12.5 640.0 2;PP 9 10 nan -5;PP 10 10 inf inf"}}));
        CHECK(e.send_request("GEN 3", {1, 2, 3}));
        const Run r = run(e);
        CHECK(r.got_done);
        CHECK(r.pp.size() == 5);
        if (r.pp.size() == 5) {
            CHECK(r.pp[0].pp_done == 3 && r.pp[0].pp_total == 10);
            CHECK(r.pp[0].pp_ms == -1 && r.pp[0].pp_tps == -1);    // an older engine: no time, no speed
            CHECK(r.pp[1].pp_done == 6 && r.pp[1].pp_total == 10);
            CHECK(r.pp[1].pp_ms == 250.0 && r.pp[1].pp_tps == 40.0);
            CHECK(r.pp[2].pp_done == 8 && r.pp[2].pp_total == 10);
            CHECK(r.pp[2].pp_ms == 12.5 && r.pp[2].pp_tps == 640.0);
            CHECK(r.pp[3].pp_done == 9 && r.pp[3].pp_total == 10);
            CHECK(r.pp[3].pp_ms == -1 && r.pp[3].pp_tps == -1);    // nan and a negative speed are not figures
            CHECK(r.pp[4].pp_done == 10 && r.pp[4].pp_total == 10);
            CHECK(r.pp[4].pp_ms == -1 && r.pp[4].pp_tps == -1);    // nor is infinity (nan already fails ">= 0")
        }
        e.quit();
    }

    // 12: batch wire protocol (INFO batch_slots, BGEN, BADM, interleaved BT, BSTOP, BDONE)
    {
        ++cases;
        Engine e;
        CHECK(start(e, script, {{"FAKE_BATCH_SLOTS", "2"}, {"FAKE_DELAY_MS", "2"}}));
        CHECK(e.batch_slots() == 2);
        // Admit slot 0 (tokens 11, 12, 13, 14) and slot 1 (tokens 21, 22, 23, 24)
        CHECK(e.send_bgen("BGEN 0 4", {11, 12, 13, 14}));
        std::vector<int32_t> s0, s1;
        bool badm0 = false, badm1 = false, done0 = false, done1 = false;
        std::string fin0, fin1;
        EngineLine l;
        const int64_t deadline = Engine::now_ms() + 10000;
        while ((!badm0 || !badm1 || !done0 || !done1) && Engine::now_ms() < deadline) {
            if (!e.next_line(l, 50)) continue;
            if (l.kind == EngineLine::TOKEN) {
                if (!badm0) s0.push_back(l.token);
                else s1.push_back(l.token);
            } else if (l.kind == EngineLine::BADM) {
                if (l.slot == 0) {
                    badm0 = true;
                    CHECK(l.badm_continues);
                    CHECK(e.send_bgen("BGEN 1 4", {21, 22, 23, 24}));
                } else if (l.slot == 1) {
                    badm1 = true;
                    CHECK(l.badm_continues);
                    CHECK(e.bstop(1));   // stop slot 1 early while slot 0 finishes normally
                }
            } else if (l.kind == EngineLine::BTOKEN) {
                if (l.slot == 0) s0.push_back(l.token);
                else if (l.slot == 1) s1.push_back(l.token);
            } else if (l.kind == EngineLine::BDONE) {
                if (l.slot == 0) { done0 = true; fin0 = l.finish; }
                else if (l.slot == 1) { done1 = true; fin1 = l.finish; }
            }
        }
        CHECK(badm0 && badm1 && done0 && done1);
        CHECK((s0 == std::vector<int32_t>{11, 12, 13, 14}));
        CHECK(fin0 == "length");
        CHECK(!s1.empty() && s1.size() <= 4 && s1[0] == 21);
        CHECK(fin1 == "cancel" || fin1 == "length");
        e.quit();
    }

    // 13: BYIELD -> YIELDED -> DONE cancel -> BADM 0
    {
        ++cases;
        Engine e;
        CHECK(start(e, script, {{"FAKE_BATCH_SLOTS", "2"}, {"FAKE_YIELD_STEPS", "4"}, {"FAKE_DELAY_MS", "20"}}));
        CHECK(e.send_bgen("BGEN 0 4", {1, 2, 3, 4, 5, 6, 7, 8}));
        bool got_pp = false, got_yielded = false, got_done = false, got_badm0 = false;
        long long y_at = -1;
        EngineLine l;
        const int64_t deadline = Engine::now_ms() + 10000;
        while (!got_badm0 && Engine::now_ms() < deadline) {
            if (!e.next_line(l, 50)) continue;
            if (l.kind == EngineLine::PP && !got_pp) {
                got_pp = true;
                CHECK(e.byield(0));
            } else if (l.kind == EngineLine::YIELDED) {
                got_yielded = (l.slot == 0);
                y_at = l.yielded_at;
            } else if (l.kind == EngineLine::DONE) {
                got_done = (l.finish == "cancel");
            } else if (l.kind == EngineLine::BADM) {
                got_badm0 = (l.slot == 0 && !l.badm_continues);
            }
        }
        CHECK(got_pp && got_yielded && y_at > 0 && got_done && got_badm0);
        e.quit();
    }

    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::printf("engine_test: %d cases passed\n", cases);
    return 0;
}
