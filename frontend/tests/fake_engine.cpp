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
#include <fstream>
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

// A BYIELD <slot> that came during a prompt read: returns slot or -1.
int take_byield() {
    std::lock_guard<std::mutex> lk(mu);
    for (auto it = lines.begin(); it != lines.end(); ++it) {
        if (it->rfind("BYIELD", 0) == 0) {
            const int s = it->size() > 7 ? std::atoi(it->c_str() + 7) : -1;
            lines.erase(it);
            return s;
        }
    }
    return -1;
}

struct FakeSlot {
    bool active = false;
    bool stop   = false;
    long max_new = 0;
    long produced = 0;
    std::vector<long> tokens;   // remaining tokens to emit after token 0
    size_t cursor = 0;
};

// Drain any queued BSTOP lines into `slots`.
void take_bstops(std::vector<FakeSlot> & slots) {
    std::lock_guard<std::mutex> lk(mu);
    for (auto it = lines.begin(); it != lines.end();) {
        if (it->rfind("BSTOP ", 0) == 0) {
            const int b = std::atoi(it->c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) {
                slots[(size_t) b].stop = true;
            }
            it = lines.erase(it);
        } else {
            ++it;
        }
    }
}

bool any_slot_active(const std::vector<FakeSlot> & slots) {
    for (const auto & s : slots) {
        if (s.active) {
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

void step_slots(std::vector<FakeSlot> & slots) {
    take_bstops(slots);
    const long delay_ms = env_num("FAKE_DELAY_MS", 0);
    if (delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        take_bstops(slots);
    }
    for (size_t b = 0; b < slots.size(); ++b) {
        FakeSlot & sl = slots[b];
        if (!sl.active) {
            continue;
        }
        if (sl.stop) {
            say("BDONE " + std::to_string(b) + " " + std::to_string(sl.produced) + " cancel 1.0");
            sl.active = false;
            continue;
        }
        const long tok = sl.cursor < sl.tokens.size() ? sl.tokens[sl.cursor++] : 100;
        ++sl.produced;
        say("BT " + std::to_string(b) + " " + std::to_string(tok));
        if (sl.produced >= sl.max_new || sl.cursor >= sl.tokens.size()) {
            const char * fin = sl.cursor >= sl.tokens.size() && sl.produced < sl.max_new ? "stop" : "length";
            say("BDONE " + std::to_string(b) + " " + std::to_string(sl.produced) + " " + fin + " 1.0");
            sl.active = false;
        }
    }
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

// Optional scripted replies (FAKE_RULES_FILE) for end-to-end multi-session isolation tests:
//   Each line: <trigger_id>|<full_reply_ids>|<close_think_id>|<post_close_ids>
//   If `ids` contains `trigger_id`, returns the continuation of `full_reply_ids` (skipping any prefix already
//   appended at the end of `ids` from solo->batch promotion or batch->solo demotion), or if `close_think_id`
//   appears in `ids` after `trigger_id` (e.g. thinking-cap forced close), returns the continuation of `post_close_ids`.
struct FakeRule {
    long trigger = -1;
    std::vector<long> full;
    long close_think = -1;
    std::vector<long> after_close;
};

std::vector<long> parse_long_csv(const std::string & s) {
    std::vector<long> out;
    for (const std::string & tok : split(s, ',')) {
        if (!tok.empty()) {
            out.push_back(std::strtol(tok.c_str(), nullptr, 10));
        }
    }
    return out;
}

const std::vector<FakeRule> & load_rules() {
    static const std::vector<FakeRule> rules = [] {
        std::vector<FakeRule> out;
        const char * path = std::getenv("FAKE_RULES_FILE");
        if (path == nullptr || *path == '\0') {
            return out;
        }
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) {
                line.pop_back();
            }
            if (line.empty() || line[0] == '#') {
                continue;
            }
            const auto parts = split(line, '|');
            if (parts.size() < 2) {
                continue;
            }
            FakeRule r;
            r.trigger = std::strtol(parts[0].c_str(), nullptr, 10);
            r.full = parse_long_csv(parts[1]);
            if (parts.size() >= 4 && !parts[2].empty()) {
                r.close_think = std::strtol(parts[2].c_str(), nullptr, 10);
                r.after_close = parse_long_csv(parts[3]);
            }
            out.push_back(std::move(r));
        }
        return out;
    }();
    return rules;
}

bool match_rule_reply(const std::vector<long> & ids, std::vector<long> & reply) {
    const auto & rules = load_rules();
    if (rules.empty()) {
        return false;
    }
    // Find the last trigger present in ids (supports multi-turn prompts where latest turn carries new marker)
    const FakeRule * matched = nullptr;
    size_t trigger_pos = 0;
    for (size_t idx = 0; idx < ids.size(); ++idx) {
        for (const auto & r : rules) {
            if (ids[idx] == r.trigger) {
                matched = &r;
                trigger_pos = idx;
            }
        }
    }
    if (matched == nullptr) {
        return false;
    }
    // If close_think_id appeared after trigger (thinking cap forced </think>), continue from after_close
    if (matched->close_think >= 0 && !matched->after_close.empty()) {
        size_t close_pos = std::string::npos;
        for (size_t idx = trigger_pos + 1; idx < ids.size(); ++idx) {
            if (ids[idx] == matched->close_think) {
                close_pos = idx;
            }
        }
        if (close_pos != std::string::npos) {
            const size_t tail_len = ids.size() - (close_pos + 1);
            size_t already = 0;
            if (tail_len <= matched->after_close.size()) {
                bool ok = true;
                for (size_t k = 0; k < tail_len; ++k) {
                    if (ids[close_pos + 1 + k] != matched->after_close[k]) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    already = tail_len;
                }
            }
            reply.assign(matched->after_close.begin() + (std::ptrdiff_t) already, matched->after_close.end());
            return true;
        }
    }
    // Otherwise find the longest prefix of matched->full that matches the suffix of ids (promotion/demotion resume)
    size_t already = 0;
    const size_t max_k = std::min(ids.size(), matched->full.size());
    for (size_t k = max_k; k >= 1; --k) {
        bool ok = true;
        for (size_t j = 0; j < k; ++j) {
            if (ids[ids.size() - k + j] != matched->full[j]) {
                ok = false;
                break;
            }
        }
        if (ok) {
            already = k;
            break;
        }
    }
    reply.assign(matched->full.begin() + (std::ptrdiff_t) already, matched->full.end());
    return true;
}

void request(const std::string & line, std::vector<FakeSlot> & slots, int admit_slot = -1, long admit_max_new = 0) {
    const std::vector<std::string> words = split(line, ' ');
    const long max_new = admit_slot >= 0 ? 1 : (words.size() > 1 ? std::strtol(words[1].c_str(), nullptr, 10) : 0);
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
    const long pre_resume_ms = env_num("FAKE_PRE_RESUME_MS", 0);
    if (pre_resume_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(pre_resume_ms));
    }
    if (env_num("FAKE_CLEAR_STOP_ON_GEN", 0) != 0) {
        // Mirror strata / strata-poly: clear any STOP that arrived before this request began
        while (take_stop()) {}
    }
    if (env_num("FAKE_EMIT_RESUME", 0) != 0) {
        say("RESUME 0");
    }
    const long n_tokens = env_num("FAKE_N_TOKENS", -1);
    const long delay_ms = env_num("FAKE_DELAY_MS", 0);
    const long die_after = env_num("FAKE_DIE_AFTER", -1);
    const long prompt_n = env_num("FAKE_PROMPT_N", (long) ids.size());
    const long yield_steps = env_num("FAKE_YIELD_STEPS", 0);
    const long yield_min_prompt = env_num("FAKE_YIELD_MIN_PROMPT", 0);
    if (const char * pp = std::getenv("FAKE_PP")) {
        for (const std::string & l : split(pp, ';')) {
            if (!l.empty()) {
                say(l);
            }
        }
    }
    // Optional chunked-prefill simulation for BYIELD testing
    if (admit_slot >= 0 && yield_steps > 0 && (long) ids.size() >= yield_min_prompt) {
        const long total = (long) ids.size();
        for (long step = 1; step <= yield_steps; ++step) {
            const long done = (total * step) / (yield_steps + 1);
            say("PP " + std::to_string(done) + " " + std::to_string(total) + " 10.0 1000.0");
            if (delay_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }
            const int ys = take_byield();
            if (ys == admit_slot) {
                say("YIELDED " + std::to_string(admit_slot) + " " + std::to_string(done));
                say("DONE 0 " + std::to_string(prompt_n) + " 0.0 0.0 cancel");
                say("BADM " + std::to_string(admit_slot) + " 0");
                return;
            }
            if (take_stop()) {
                say("DONE 0 " + std::to_string(prompt_n) + " 0.0 0.0 cancel");
                say("BADM " + std::to_string(admit_slot) + " 0");
                return;
            }
            if (any_slot_active(slots)) {
                step_slots(slots);
            }
        }
    }
    std::vector<long> scripted;
    const bool use_scripted = match_rule_reply(ids, scripted);
    const long have = use_scripted ? (long) scripted.size() : (n_tokens >= 0 ? n_tokens : (long) ids.size());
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
        const long out_tok = use_scripted ? scripted[(size_t) k] : (n_tokens >= 0 ? 100 : ids[(size_t) k]);
        say("T " + std::to_string(out_tok));
        ++produced;
        if (delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
    }
    if (die_after >= 0 && produced == die_after) {
        leave((int) die_after);
    }
    say("DONE " + std::to_string(produced) + " " + std::to_string(prompt_n) + " 0.0 0.0 " + finish);
    if (admit_slot >= 0) {
        const bool cont = finish == "length" && produced == 1 && admit_max_new > 1 && have > 1;
        if (cont) {
            FakeSlot & sl = slots[(size_t) admit_slot];
            sl = FakeSlot{};
            sl.active   = true;
            sl.max_new  = admit_max_new;
            sl.produced = 1;
            sl.tokens.reserve((size_t) (have - 1));
            for (long k = 1; k < have; ++k) {
                sl.tokens.push_back(use_scripted ? scripted[(size_t) k] : (n_tokens >= 0 ? 100 : ids[(size_t) k]));
            }
        }
        say("BADM " + std::to_string(admit_slot) + " " + (cont ? "1" : "0"));
    }
}

}  // namespace

int main(int argc, char ** argv) {
    long batch_slots = env_num("FAKE_BATCH_SLOTS", 0);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--plan") == 0) {
            say("plan: model fake strata-poly");
            return (int) env_num("FAKE_PLAN_EXIT", 0);
        }
        if ((std::strcmp(argv[i], "--batch") == 0 || std::strcmp(argv[i], "--slots") == 0) && i + 1 < argc) {
            batch_slots = std::strtol(argv[++i], nullptr, 10);
        }
    }
    if (batch_slots < 0) batch_slots = 0;
    std::vector<FakeSlot> slots((size_t) batch_slots);

    std::string info = "INFO engine=fake pid=" + std::to_string((long) fake_getpid()) + " argc=" + std::to_string(argc);
    if (batch_slots > 0) {
        info += " batch_slots=" + std::to_string(batch_slots);
    }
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
        bool got_line = false;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (any_slot_active(slots)) {
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    got_line = true;
                }
            } else {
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
                got_line = true;
            }
        }
        if (!got_line) {
            step_slots(slots);
            continue;
        }
        if (line == "QUIT") {
            leave(0);
        }
        if (line.rfind("BSTOP ", 0) == 0) {
            const int b = std::atoi(line.c_str() + 6);
            if (b >= 0 && b < (int) slots.size()) {
                slots[(size_t) b].stop = true;
            }
            continue;
        }
        if (line.rfind("BYIELD", 0) == 0) {
            continue;
        }
        if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            const bool img = line[4] == 'I';
            char * e1 = nullptr;
            const long b = std::strtol(line.c_str() + (img ? 6 : 5), &e1, 10);
            char * e2 = nullptr;
            const long mn = std::strtol(e1, &e2, 10);
            if (b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || mn < 1 || e2 == e1) {
                say("ERR BGEN: no such free slot (--batch " + std::to_string(slots.size()) + ") or a bad max_new");
                continue;
            }
            const std::string gen_line = std::string(img ? "GENI 1" : "GEN 1") + e2;
            request(gen_line, slots, (int) b, mn);
            continue;
        }
        if (line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0) {
            request(line, slots);
        }
        // STOP between requests and anything else: nothing to do
    }
}
