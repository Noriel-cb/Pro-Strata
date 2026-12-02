// Pro-Strata: a stand-in for an engine (strata, strata-poly), for engine_test and plan_test. C++ library only; written
// from what engine_test.cpp expects of upstream's Python fake engine, which is not shipped here. No GPU, no model.
//
// It speaks the engines' lines (docs/BACKENDS.md, "How a backend works") on stdin/stdout:
//   at start   INFO engine=fake pid=<pid> argc=<n> arg<i>=<hex of argv[i]> env_<NAME>=<hex of its value, "-" unset>
//              (NAME: each name in FAKE_SHOW_ENV, comma-separated), then READY <FAKE_CONTEXT or 4096> stop
//   GEN <max_new> [key=value...] <id,id,...>   (GENI the same): the prompt's ids back as `T <id>` lines, at most
//              max_new (finish stop, or length when cut), then DONE <produced> <prompt> 0.0 0.0 <finish>
//   STOP       during a request: it ends with finish cancel
//   QUIT       it leaves (exit 0); so does the end of stdin, unless FAKE_IGNORE_EOF=1 (it then sleeps until killed)
// Environment: FAKE_N_TOKENS=n: n tokens of id 100 in place of the prompt's; FAKE_DELAY_MS: the pause between tokens;
// FAKE_ERR=text: every request is answered `ERR text`; FAKE_DIE_AFTER=k: exit code k after k tokens; FAKE_PROMPT_N=n:
// DONE reports n as the prompt size; FAKE_PP=line;line...: those lines (`PP ...`) first, as an engine's prompt progress.
// Started with --plan it prints `plan: model fake strata-poly` and exits with
// FAKE_PLAN_EXIT (0 when unset). Every line is flushed; stdin is read on its own thread so STOP is seen mid-request.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define fake_getpid _getpid
#else
#include <unistd.h>
#define fake_getpid getpid
#endif

namespace {

std::mutex mu;
std::condition_variable cv;
std::deque<std::string> lines;   // read from stdin, not yet handled
bool at_eof = false;

void read_stdin() {
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::lock_guard<std::mutex> lk(mu);
        lines.push_back(line);
        cv.notify_all();
    }
    std::lock_guard<std::mutex> lk(mu);
    at_eof = true;
    cv.notify_all();
}

// A STOP that came after the request began (any line before it was read earlier): taken out of the queue.
bool take_stop() {
    std::lock_guard<std::mutex> lk(mu);
    for (auto it = lines.begin(); it != lines.end(); ++it) {
        if (*it == "STOP") {
            lines.erase(it);
            return true;
        }
    }
    return false;
}

// Leaves without running static destructors: the stdin thread may still be inside a read that uses them.
[[noreturn]] void leave(int code) {
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(code);
}

void say(const std::string & s) {
    std::fputs(s.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

std::string hex(const std::string & s) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    for (unsigned char c : s) {
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 15]);
    }
    return out;
}

long env_num(const char * name, long fallback) {
    const char * v = std::getenv(name);
    return v != nullptr && *v != '\0' ? std::strtol(v, nullptr, 10) : fallback;
}

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i <= s.size()) {
        const size_t j = s.find(sep, i);
        out.push_back(s.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) {
            break;
        }
        i = j + 1;
    }
    return out;
}

void request(const std::string & line) {
    const std::vector<std::string> words = split(line, ' ');
    const long max_new = words.size() > 1 ? std::strtol(words[1].c_str(), nullptr, 10) : 0;
    std::vector<long> ids;
    if (words.size() > 2) {
        for (const std::string & id : split(words.back(), ',')) {
            if (!id.empty()) {
                ids.push_back(std::strtol(id.c_str(), nullptr, 10));
            }
        }
    }
    if (const char * e = std::getenv("FAKE_ERR")) {
        say(std::string("ERR ") + e);
        return;
    }
    const long n_tokens = env_num("FAKE_N_TOKENS", -1);
    const long delay_ms = env_num("FAKE_DELAY_MS", 0);
    const long die_after = env_num("FAKE_DIE_AFTER", -1);
    const long prompt_n = env_num("FAKE_PROMPT_N", (long) ids.size());
    if (const char * pp = std::getenv("FAKE_PP")) {
        for (const std::string & l : split(pp, ';')) {
            if (!l.empty()) {
                say(l);
            }
        }
    }
    const long have = n_tokens >= 0 ? n_tokens : (long) ids.size();
    const long count = have < max_new ? have : max_new;
    std::string finish = have > max_new ? "length" : "stop";
    long produced = 0;
    for (long k = 0; k < count; ++k) {
        if (take_stop()) {
            finish = "cancel";
            break;
        }
        if (die_after >= 0 && produced == die_after) {
            leave((int) die_after);
        }
        say("T " + std::to_string(n_tokens >= 0 ? 100 : ids[(size_t) k]));
        ++produced;
        if (delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
    }
    if (die_after >= 0 && produced == die_after) {
        leave((int) die_after);
    }
    say("DONE " + std::to_string(produced) + " " + std::to_string(prompt_n) + " 0.0 0.0 " + finish);
}

}  // namespace

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--plan") == 0) {
            say("plan: model fake strata-poly");
            return (int) env_num("FAKE_PLAN_EXIT", 0);
        }
    }
    std::string info = "INFO engine=fake pid=" + std::to_string((long) fake_getpid()) + " argc=" + std::to_string(argc);
    for (int i = 0; i < argc; ++i) {
        info += " arg" + std::to_string(i) + "=" + hex(argv[i]);
    }
    if (const char * show = std::getenv("FAKE_SHOW_ENV")) {
        for (const std::string & name : split(show, ',')) {
            if (name.empty()) {
                continue;
            }
            const char * v = std::getenv(name.c_str());
            info += " env_" + name + "=" + (v != nullptr ? hex(v) : std::string("-"));
        }
    }
    say(info);
    say("READY " + std::to_string(env_num("FAKE_CONTEXT", 4096)) + " stop");

    std::thread(read_stdin).detach();   // still blocked in a read when this process leaves
    const bool ignore_eof = env_num("FAKE_IGNORE_EOF", 0) == 1;
    while (true) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [] { return !lines.empty() || at_eof; });
            if (lines.empty()) {
                lk.unlock();
                if (!ignore_eof) {
                    leave(0);
                }
                while (true) {   // the front end is gone and this is told to outlive it: only a kill ends it
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                }
            }
            line = lines.front();
            lines.pop_front();
        }
        if (line == "QUIT") {
            leave(0);
        }
        if (line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0) {
            request(line);
        }
        // STOP between requests and anything else: nothing to do
    }
}
