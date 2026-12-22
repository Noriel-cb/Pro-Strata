// UnbiasedStrata: the engine as a child process.
//
// The engines (`strata`, `strata-poly`) speak lines over stdin/stdout: `GEN <max_new> key=value... <id,id,...>` in,
// `T <id>` per token, `PP`, `RESUME`, `DONE ...`, `ERR ...` out, `STOP` to cancel, `QUIT` to end (docs/BACKENDS.md,
// "How a backend works"). This class owns one such child. It never blocks longer than the caller allows: the server
// loop polls it between tasks so a cancel from a disconnected client is seen within the poll interval.
//
// Linux: fork+exec, pipes, poll, and PR_SET_PDEATHSIG so the engine ends with the front end. Windows (os_win.hpp):
// CreateProcessW inside a Job Object that kills it when the front end ends, anonymous pipes, and a reader thread that
// stands in for poll() (an anonymous pipe cannot be waited on).
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "os_win.hpp"
#else
#include <fcntl.h>
#include <poll.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace strata_frontend {

#ifndef _WIN32
// Reap a dead child: kill(pid, 0) would report a zombie as alive. The pid slot is shared with quit() on another
// thread (the supervisor polls this while a SIGTERM handler shuts down), so it is read once and cleared by
// compare-exchange. Nothing here or in quit() may pass a pid that is not > 0 to kill(): kill(-1, SIGKILL) kills every
// process the user owns (it took out two whole login sessions on 2026-10-17).
inline bool child_running(std::atomic<pid_t> & pid_slot, std::string & why) {
    pid_t pid = pid_slot.load();
    if (pid <= 0) {
        return false;
    }
    int status = 0;
    const pid_t result = ::waitpid(pid, &status, WNOHANG);
    if (result == 0 || (result < 0 && errno == EINTR)) {
        return true;
    }
    if (result < 0) {
        why = std::string("waitpid: ") + std::strerror(errno);
    } else if (WIFSIGNALED(status)) {
        why = "engine killed by signal " + std::to_string(WTERMSIG(status));
    } else if (WIFEXITED(status)) {
        why = "engine exited with code " + std::to_string(WEXITSTATUS(status));
    } else {
        why = "engine exited unexpectedly";
    }
    pid_slot.compare_exchange_strong(pid, -1);
    return false;
}
#endif

// One line from the engine, already classified.
struct EngineLine {
    enum Kind { NONE, TOKEN, PP, RESUME, REUSED, DONE, ERR, INFO, OTHER, EOF_, BTOKEN, BDONE, BADM, YIELDED } kind = NONE;
    std::string raw;
    int32_t token = -1;
    // Batch slot protocol (--batch N): BT <slot> <token>, BDONE <slot> <produced> <finish> <ms>,
    // BADM <slot> <0|1>, YIELDED <slot> <tokens_read>
    int slot = -1;
    bool badm_continues = false;
    long long yielded_at = 0;
    // PP <done> <total> [<ms> <tok/s>]: the engine's time on this prompt so far and its own speed over the tokens it
    // read fresh; -1 when the line has no such figure (an older engine prints only the first two)
    long long pp_done = 0, pp_total = 0;
    double pp_ms = -1, pp_tps = -1;
    // RESUME <n> / REUSED <n>
    long long n = 0;
    // DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> [<drafts_accepted> <drafts_offered> <reused> ...]
    long long produced = 0, prompt_n = 0, draft_accepted = 0, draft_offered = 0, reused = 0;
    double prompt_ms = 0, decode_ms = 0;
    std::string finish;   // stop | length | cancel | nonfinite
    std::string message;  // ERR text
};

// A PP line's numbers into `out`. A 3rd or 4th number that is missing, not finite or below 0 stays -1.
inline void parse_pp(const std::string & line, EngineLine & out) {
    double ms = -1, tps = -1;
    const int got = std::sscanf(line.c_str(), "PP %lld %lld %lf %lf", &out.pp_done, &out.pp_total, &ms, &tps);
    if (got >= 3 && std::isfinite(ms) && ms >= 0) {
        out.pp_ms = ms;
    }
    if (got >= 4 && std::isfinite(tps) && tps >= 0) {
        out.pp_tps = tps;
    }
}

class Engine {
public:
    Engine() = default;
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;
    ~Engine() { quit(); }

    // fork+exec `executable` with `args` (args[0] is argv[0]). Must be called before any thread exists. `env`: set in
    // the child's environment where not already set (a value the operator exported wins).
    bool start(const std::string & executable, const std::vector<std::string> & args, std::string & err,
               const std::vector<std::pair<std::string, std::string>> & env = {}) {
#ifdef _WIN32
        return start_win(executable, args, err, env);
#else
        int to_child[2], from_child[2];
        if (::pipe(to_child) != 0 || ::pipe(from_child) != 0) {
            err = std::string("pipe: ") + std::strerror(errno);
            return false;
        }
#if defined(__linux__)
        const pid_t parent = ::getpid();
#endif
        const pid_t pid = ::fork();
        if (pid < 0) {
            err = std::string("fork: ") + std::strerror(errno);
            return false;
        }
        if (pid == 0) {
#if defined(__linux__)
            // The engine ends with this front end, however the front end ends. One killed while its model loads cannot
            // stop its child, and a caller's sweep that looks for the engine by name misses one started under another
            // name (strata for a model given to strata-poly): the child would keep the model in memory until it next
            // read its pipe. Kept across the wrapper's exec; the check after it covers a front end gone before it.
            ::prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (::getppid() != parent) {
                ::_exit(127);
            }
#endif
            ::dup2(to_child[0], STDIN_FILENO);
            ::dup2(from_child[1], STDOUT_FILENO);
            ::close(to_child[0]); ::close(to_child[1]); ::close(from_child[0]); ::close(from_child[1]);
            for (const auto & [k, v] : env) {
                ::setenv(k.c_str(), v.c_str(), 0);
            }
            std::vector<char *> argv;
            for (const std::string & a : args) {
                argv.push_back(const_cast<char *>(a.c_str()));
            }
            argv.push_back(nullptr);
            ::execv(executable.c_str(), argv.data());
            std::fprintf(stderr, "unbiased-strata: could not start the engine %s: %s\n", executable.c_str(), std::strerror(errno));
            ::_exit(127);
        }
        pid_ = pid;
        ::close(to_child[0]);
        ::close(from_child[1]);
        in_fd_  = to_child[1];
        out_fd_ = from_child[0];
        alive_  = true;
        return true;
#endif
    }

    // Reads start-up lines until READY. Loading a model takes minutes; `timeout_s` bounds the wait (<= 0: forever).
    // `READY <max_context> [stop]`: the context the engine actually allocated (its VRAM plan may lower the request);
    // `stop` means it honours STOP mid-request. INFO lines land in `info`.
    bool wait_ready(std::string & err, int timeout_s = 0) {
        const int64_t deadline = timeout_s > 0 ? now_ms() + (int64_t) timeout_s * 1000 : 0;
        std::string line;
        while (true) {
            int wait_ms = 1000;
            if (deadline) {
                const int64_t left = deadline - now_ms();
                if (left <= 0) {
                    err = "the engine did not become ready within " + std::to_string(timeout_s) + " s";
                    return false;
                }
                wait_ms = (int) std::min<int64_t>(left, 1000);
            }
            const int rc = read_line(line, wait_ms);
            if (rc < 0) {
                err = "the engine exited before it was ready (its messages are above)";
                return false;
            }
            if (rc == 0) {
                continue;
            }
            if (line.rfind("READY", 0) == 0) {
                char stop[16] = {0};
                long long ctx = 0;
                std::sscanf(line.c_str(), "READY %lld %15s", &ctx, stop);
                max_context_ = ctx;
                can_stop_    = std::strcmp(stop, "stop") == 0;
                ready_       = true;
                return true;
            }
            if (line.rfind("INFO ", 0) == 0) {
                parse_info(line.substr(5));
                continue;
            }
            if (line.rfind("ERR", 0) == 0) {
                err = line.size() > 4 ? line.substr(4) : "the engine reported an error";
                return false;
            }
            if (line.rfind("FATAL", 0) == 0) {
                err = line;
                return false;
            }
            // anything else before READY is chatter on stdout; the engine's log is on stderr
        }
    }

    // Writes one request line. `header` is `GEN <max_new> key=value...` or `GENI <max_new> key=value... <file>`.
    bool send_request(const std::string & header, const std::vector<int32_t> & ids) {
        std::string req = header;
        req.reserve(header.size() + ids.size() * 7 + 2);
        req += ' ';
        for (size_t i = 0; i < ids.size(); ++i) {
            if (i) {
                req += ',';
            }
            req += std::to_string(ids[i]);
        }
        req += '\n';
        busy_ = true;
        return send(req);
    }

    // Asks the engine to end the current request. Its output continues until a DONE with finish=cancel.
    bool stop() {
        return send("STOP\n");
    }

    // Writes one batch-slot admission line. `header` is `BGEN <slot> <max_new> ...` or `BGENI <slot> <max_new> ...`.
    bool send_bgen(const std::string & header, const std::vector<int32_t> & ids) {
        return send_request(header, ids);
    }

    // Asks the engine to end a decoding batch slot at its next window (ends with BDONE <slot> ... cancel).
    bool bstop(int slot) {
        return send("BSTOP " + std::to_string(slot) + "\n");
    }

    // Asks the engine to yield the current prompt read into `slot` at the next chunk boundary (YIELDED <slot> <at>).
    bool byield(int slot) {
        return send("BYIELD " + std::to_string(slot) + "\n");
    }

    // One classified line, waiting at most `timeout_ms` (0: only what is buffered). Returns false on timeout.
    // kind == EOF_ when the engine closed its stdout (it exited).
    bool next_line(EngineLine & out, int timeout_ms) {
        std::string line;
        const int rc = read_line(line, timeout_ms);
        if (rc == 0) {
            return false;
        }
        out = EngineLine{};
        out.raw = line;
        if (rc < 0) {
            out.kind = EngineLine::EOF_;
            return true;
        }
        classify(line, out);
        if (out.kind == EngineLine::DONE || out.kind == EngineLine::ERR) {
            busy_ = false;
        }
        return true;
    }

    // One command between requests with a one-line reply whose first word is `reply_prefix` (`STATS`, `VRAM`).
    bool command(const std::string & line, const char * reply_prefix, std::string & reply, std::string & err, int timeout_ms = 5000) {
        if (!alive_) { err = "the engine is not running"; return false; }
        if (!send(line + "\n")) { err = "the engine is not running"; return false; }
        std::string got;
        const int64_t deadline = now_ms() + timeout_ms;
        while (true) {
            const int64_t left = deadline - now_ms();
            if (left <= 0) { err = "no reply from the engine"; return false; }
            const int rc = read_line(got, (int) left);
            if (rc < 0) { err = "the engine exited"; return false; }
            if (rc == 0) { continue; }
            if (got.rfind(reply_prefix, 0) == 0) { reply = got; return true; }
            if (got.rfind("ERR", 0) == 0) { err = got.size() > 4 ? got.substr(4) : "the engine reported an error"; return false; }
        }
    }

    // Stop the engine: QUIT, up to 10 s for it to leave, then SIGKILL. Safe against reap_exit() on another thread.
    void quit() {
#ifdef _WIN32
        quit_win();
#else
        // Take the pid out of the shared slot first: from here only this call owns the child, and kill() below
        // targets this positive local copy, never the slot (which reads -1 once the supervisor has reaped it).
        const pid_t pid = pid_.exchange(-1);
        if (pid > 0) {
            send("QUIT\n");
            int status = 0;
            pid_t reaped = 0;
            for (int i = 0; i < 100 && (reaped = ::waitpid(pid, &status, WNOHANG)) == 0; ++i) {
                ::usleep(100 * 1000);
            }
            if (reaped == 0) {   // still running; -1 means another thread already reaped it
                ::kill(pid, SIGKILL);
                ::waitpid(pid, &status, 0);
            }
        }
        if (in_fd_  >= 0) { ::close(in_fd_);  in_fd_  = -1; }
        if (out_fd_ >= 0) { ::close(out_fd_); out_fd_ = -1; }
        alive_ = false;
#endif
    }

    // Non-blocking: has the child exited? `why` names the signal or code.
    bool reap_exit(std::string & why) {
#ifdef _WIN32
        // the handle slot is shared with quit() on another thread, as the pid slot is on Linux
        std::lock_guard<std::mutex> lk(proc_mu_);
        if (proc_ != nullptr) {
            const DWORD w = ::WaitForSingleObject(proc_, 0);
            if (w == WAIT_TIMEOUT) {
                return false;
            }
            DWORD code = 0;
            if (w != WAIT_OBJECT_0) {
                why = "WaitForSingleObject: " + win::error_text(::GetLastError());
            } else if (!::GetExitCodeProcess(proc_, &code)) {
                why = "GetExitCodeProcess: " + win::error_text(::GetLastError());
            } else {
                why = exit_words(code);
            }
            ::CloseHandle(proc_);
            proc_ = nullptr;
        }
        alive_ = false;
        return true;
#else
        if (child_running(pid_, why)) {
            return false;
        }
        alive_ = false;
        return true;
#endif
    }

    bool alive() const { return alive_; }
    bool busy()  const { return busy_; }
    bool ready() const { return ready_; }
    bool can_stop() const { return can_stop_; }
    long long max_context() const { return max_context_; }
    int batch_slots() const {
        const auto it = info_.find("batch_slots");
        if (it == info_.end()) {
            return 0;
        }
        const int n = std::atoi(it->second.c_str());
        return n > 0 ? n : 0;
    }
    const std::map<std::string, std::string> & info() const { return info_; }
#ifdef _WIN32
    unsigned long pid() const { return pid_win_; }
#else
    pid_t pid() const { return pid_; }
#endif

    static int64_t now_ms() {
#ifdef _WIN32
        return (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
#else
        struct timespec ts;
        ::clock_gettime(CLOCK_MONOTONIC, &ts);
        return (int64_t) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
#endif
    }

private:
    bool send(const std::string & s) {
#ifdef _WIN32
        if (in_h_ == nullptr) {
            return false;
        }
        size_t off = 0;
        while (off < s.size()) {
            DWORD n = 0;
            const DWORD want = (DWORD) std::min<size_t>(s.size() - off, (size_t) 1 << 30);
            if (!::WriteFile(in_h_, s.data() + off, want, &n, nullptr) || n == 0) {
                alive_ = false;
                return false;
            }
            off += (size_t) n;
        }
        return true;
#else
        if (in_fd_ < 0) {
            return false;
        }
        size_t off = 0;
        while (off < s.size()) {
            const ssize_t n = ::write(in_fd_, s.data() + off, s.size() - off);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                alive_ = false;
                return false;
            }
            off += (size_t) n;
        }
        return true;
#endif
    }

    // 1: a line; 0: timeout; -1: EOF/error
    int read_line(std::string & line, int timeout_ms) {
        const int64_t deadline = now_ms() + timeout_ms;
#ifdef _WIN32
        // the reader thread fills inbox_; the same answers as poll() and read() below
        std::unique_lock<std::mutex> lk(inbox_mu_);
        while (true) {
            if (!inbox_.empty()) {
                buf_.append(inbox_);
                inbox_.clear();
                inbox_cv_.notify_all();   // a reader waiting for room
            }
            const size_t nl = buf_.find('\n');
            if (nl != std::string::npos) {
                line.assign(buf_, 0, nl);
                buf_.erase(0, nl + 1);
                while (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                return 1;
            }
            if (inbox_eof_) {
                // EOF: the engine closed stdout. Hand out what is buffered without a newline, then -1.
                if (!buf_.empty()) {
                    line.swap(buf_);
                    buf_.clear();
                    return 1;
                }
                alive_ = false;
                return -1;
            }
            const int64_t left = timeout_ms <= 0 ? 0 : deadline - now_ms();
            if (left <= 0) {
                return 0;
            }
            inbox_cv_.wait_for(lk, std::chrono::milliseconds(left));
        }
#else
        while (true) {
            const size_t nl = buf_.find('\n');
            if (nl != std::string::npos) {
                line.assign(buf_, 0, nl);
                buf_.erase(0, nl + 1);
                while (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                return 1;
            }
            if (out_fd_ < 0) {
                return -1;
            }
            int wait = timeout_ms <= 0 ? 0 : (int) std::max<int64_t>(0, deadline - now_ms());
            struct pollfd pfd = { out_fd_, POLLIN, 0 };
            const int pr = ::poll(&pfd, 1, wait);
            if (pr < 0) {
                if (errno == EINTR) {
                    continue;
                }
                alive_ = false;
                return -1;
            }
            if (pr == 0) {
                return 0;
            }
            char chunk[65536];
            const ssize_t n = ::read(out_fd_, chunk, sizeof chunk);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                // EOF: the engine closed stdout. Hand out what is buffered without a newline, then -1.
                if (!buf_.empty()) {
                    line.swap(buf_);
                    buf_.clear();
                    return 1;
                }
                alive_ = false;
                return -1;
            }
            buf_.append(chunk, (size_t) n);
        }
#endif
    }

    void parse_info(const std::string & kv) {
        size_t i = 0;
        while (i < kv.size()) {
            while (i < kv.size() && kv[i] == ' ') ++i;
            const size_t j = kv.find(' ', i);
            const std::string tok = kv.substr(i, j == std::string::npos ? std::string::npos : j - i);
            const size_t eq = tok.find('=');
            if (eq != std::string::npos) {
                info_[tok.substr(0, eq)] = tok.substr(eq + 1);
            }
            if (j == std::string::npos) break;
            i = j + 1;
        }
    }

    static void classify(const std::string & line, EngineLine & out) {
        if (line.size() > 2 && line[0] == 'T' && line[1] == ' ') {
            out.kind  = EngineLine::TOKEN;
            out.token = (int32_t) std::atoi(line.c_str() + 2);
        } else if (line.rfind("BT ", 0) == 0) {
            int slot = -1;
            int32_t tok = -1;
            if (std::sscanf(line.c_str(), "BT %d %d", &slot, &tok) == 2) {
                out.kind  = EngineLine::BTOKEN;
                out.slot  = slot;
                out.token = tok;
            } else {
                out.kind = EngineLine::OTHER;
            }
        } else if (line.rfind("BDONE ", 0) == 0) {
            int slot = -1;
            long long produced = 0;
            char finish[32] = {0};
            double ms = 0.0;
            const int got = std::sscanf(line.c_str(), "BDONE %d %lld %31s %lf", &slot, &produced, finish, &ms);
            if (got >= 3) {
                out.kind      = EngineLine::BDONE;
                out.slot      = slot;
                out.produced  = produced;
                out.finish    = finish;
                out.decode_ms = got >= 4 && std::isfinite(ms) ? ms : 0.0;
            } else {
                out.kind = EngineLine::OTHER;
            }
        } else if (line.rfind("BADM ", 0) == 0) {
            int slot = -1, cont = 0;
            if (std::sscanf(line.c_str(), "BADM %d %d", &slot, &cont) == 2) {
                out.kind           = EngineLine::BADM;
                out.slot           = slot;
                out.badm_continues = (cont != 0);
            } else {
                out.kind = EngineLine::OTHER;
            }
        } else if (line.rfind("YIELDED ", 0) == 0) {
            int slot = -1;
            long long at = 0;
            if (std::sscanf(line.c_str(), "YIELDED %d %lld", &slot, &at) == 2) {
                out.kind       = EngineLine::YIELDED;
                out.slot       = slot;
                out.yielded_at = at;
            } else {
                out.kind = EngineLine::OTHER;
            }
        } else if (line.rfind("DONE ", 0) == 0) {
            char finish[32] = {0};
            // DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused> ...
            const int got = std::sscanf(line.c_str(), "DONE %lld %lld %lf %lf %31s %lld %lld %lld", &out.produced, &out.prompt_n,
                                        &out.prompt_ms, &out.decode_ms, finish, &out.draft_accepted, &out.draft_offered, &out.reused);
            out.kind   = EngineLine::DONE;
            out.finish = got >= 5 ? finish : "stop";
        } else if (line.rfind("PP ", 0) == 0) {
            out.kind = EngineLine::PP;
            parse_pp(line, out);
        } else if (line.rfind("RESUME ", 0) == 0) {
            out.kind = EngineLine::RESUME;
            out.n = std::atoll(line.c_str() + 7);
        } else if (line.rfind("REUSED ", 0) == 0) {
            out.kind = EngineLine::REUSED;
            out.n = std::atoll(line.c_str() + 7);
        } else if (line.rfind("ERR", 0) == 0) {
            out.kind    = EngineLine::ERR;
            out.message = line.size() > 4 ? line.substr(4) : "the engine reported an error";
        } else if (line.rfind("FATAL", 0) == 0) {
            out.kind    = EngineLine::ERR;
            out.message = line;
        } else if (line.rfind("INFO ", 0) == 0 || line.rfind("WARN ", 0) == 0) {
            out.kind = EngineLine::INFO;
        } else {
            out.kind = EngineLine::OTHER;
        }
    }

#ifdef _WIN32
    bool start_win(const std::string & executable, const std::vector<std::string> & args, std::string & err,
                   const std::vector<std::pair<std::string, std::string>> & env) {
        if (reader_.joinable()) {
            err = "the engine was already started";
            return false;
        }
        SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
        HANDLE in_r = nullptr, in_w = nullptr, out_r = nullptr, out_w = nullptr;
        if (!::CreatePipe(&in_r, &in_w, &sa, 0)) {
            err = "CreatePipe: " + win::error_text(::GetLastError());
            return false;
        }
        if (!::CreatePipe(&out_r, &out_w, &sa, 0)) {
            err = "CreatePipe: " + win::error_text(::GetLastError());
            win::close_handle(in_r);
            win::close_handle(in_w);
            return false;
        }
        // this process's ends are not inherited (the handle list in spawn() already names only the child's)
        ::SetHandleInformation(in_w, HANDLE_FLAG_INHERIT, 0);
        ::SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
        HANDLE err_h = win::inheritable_std(STD_ERROR_HANDLE, true);   // the engine's log: this process's stderr
        win::Child c;
        const bool ok = win::spawn(executable, args, env, in_r, out_w, err_h, /* new_group */ true, c, err);
        win::close_handle(in_r);
        win::close_handle(out_w);
        win::close_handle(err_h);
        if (!ok) {
            win::close_handle(in_w);
            win::close_handle(out_r);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(proc_mu_);
            proc_ = c.process;
        }
        pid_win_ = c.pid;
        in_h_    = in_w;
        out_h_   = out_r;
        {
            std::lock_guard<std::mutex> lk(inbox_mu_);
            inbox_.clear();
            inbox_eof_   = false;
            stop_reader_ = false;
        }
        reader_done_ = false;
        reader_tid_  = 0;
        reader_ = std::thread([this, h = out_r] { reader_loop(h); });
        alive_ = true;
        return true;
    }

    // Blocking reads of the engine's stdout into inbox_, at most kInboxMax bytes ahead of the reader of lines (a full
    // inbox holds the engine back, as a full pipe does on Linux). Ends at EOF (ERROR_BROKEN_PIPE), on any read error
    // and when quit() asks (stop_reader_, or a cancelled read).
    void reader_loop(HANDLE h) {
        reader_tid_ = ::GetCurrentThreadId();   // for quit(): CancelSynchronousIo needs this thread's handle
        std::vector<char> chunk(65536);
        while (true) {
            {
                std::unique_lock<std::mutex> lk(inbox_mu_);
                inbox_cv_.wait(lk, [this] { return stop_reader_ || inbox_.size() < kInboxMax; });
                if (stop_reader_) {
                    break;
                }
            }
            DWORD n = 0;
            const BOOL ok = ::ReadFile(h, chunk.data(), (DWORD) chunk.size(), &n, nullptr);
            std::lock_guard<std::mutex> lk(inbox_mu_);
            if (!ok) {
                inbox_eof_ = true;
                inbox_cv_.notify_all();
                break;
            }
            inbox_.append(chunk.data(), (size_t) n);
            inbox_cv_.notify_all();
        }
        reader_done_ = true;
    }

    // QUIT, up to 10 s for the engine to leave, then TerminateProcess (Linux: SIGKILL). Safe against reap_exit().
    void quit_win() {
        HANDLE h = nullptr;
        {
            std::lock_guard<std::mutex> lk(proc_mu_);   // from here only this call owns the process
            h = proc_;
            proc_ = nullptr;
        }
        if (h != nullptr) {
            send("QUIT\n");
            if (::WaitForSingleObject(h, 10000) != WAIT_OBJECT_0) {
                ::TerminateProcess(h, 1);
                ::WaitForSingleObject(h, INFINITE);
            }
            ::CloseHandle(h);
        }
        win::close_handle(in_h_);
        if (reader_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(inbox_mu_);
                stop_reader_ = true;
            }
            inbox_cv_.notify_all();
            // a read still blocked (a process the engine started may hold its stdout open) is cancelled; asked again
            // until the thread is out, since a cancel that comes between two reads is lost
            HANDLE th = nullptr;
            while (!reader_done_) {
                if (th == nullptr && reader_tid_ != 0) {
                    th = ::OpenThread(THREAD_TERMINATE, FALSE, reader_tid_);   // the right CancelSynchronousIo needs
                }
                if (th != nullptr) {
                    ::CancelSynchronousIo(th);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            win::close_handle(th);
            reader_.join();
        }
        win::close_handle(out_h_);
        {
            std::lock_guard<std::mutex> lk(inbox_mu_);
            inbox_eof_ = true;
        }
        alive_ = false;
    }

    static constexpr size_t kInboxMax = (size_t) 1 << 20;
    std::mutex proc_mu_;
    HANDLE proc_    = nullptr;   // the engine's process, nullptr once reaped or quit
    DWORD  pid_win_ = 0;
    HANDLE in_h_    = nullptr;   // the write end of its stdin
    HANDLE out_h_   = nullptr;   // the read end of its stdout (read by reader_ only)
    std::thread reader_;
    std::mutex inbox_mu_;
    std::condition_variable inbox_cv_;
    std::string inbox_;          // bytes read, not yet taken by read_line (guarded by inbox_mu_)
    bool inbox_eof_   = true;    // the engine's stdout ended, or there is none (guarded by inbox_mu_)
    bool stop_reader_ = false;   // (guarded by inbox_mu_)
    std::atomic<bool> reader_done_{false};
    std::atomic<DWORD> reader_tid_{0};
#else
    std::atomic<pid_t> pid_{-1};
    int in_fd_   = -1;
    int out_fd_  = -1;
#endif
    std::string buf_;
    std::atomic<bool> alive_{false};
    bool busy_      = false;
    bool ready_     = false;
    bool can_stop_  = false;
    long long max_context_ = 0;
    std::map<std::string, std::string> info_;
};

} // namespace strata_frontend
