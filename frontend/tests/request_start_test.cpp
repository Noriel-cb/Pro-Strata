// Pro-Strata: the order of a request's first steps (frontend/request_start.hpp, strata_context.cpp's launch) against
// the fake engine (frontend/tests/fake_engine.cpp). No GPU, no model, no llama.cpp. Linux and Windows.
//
//   request_start_test <fake_engine>
//
// The results go to a queue that a client thread reads, as the HTTP side reads queue_results: for a streaming request
// the first result it gets is the begin result (the 200 and the stream headers), and what comes after it is written
// inside the stream. The picture step is a stand-in for picture_rows() on the CPU: a pause, then rows or an error.
// Cases:
//   a. streaming, a slow picture: the client has the begin result while the picture is still being encoded; the
//      engine's tokens follow it
//   b. streaming, the picture fails after the pause: begin, then the error (in the stream)
//   c. streaming, the engine is not running: the error alone, no begin result (a check before it: the plain error
//      response with its own status, unchanged)
//   d. not streaming, the picture fails: the error alone, no begin result (unchanged)
//   e. not streaming, a slow picture: no begin result; the engine's tokens
//   f. streaming, the engine stops while the picture is encoded: begin, then the error (in the stream)
#include "engine.hpp"
#include "request_start.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using strata_frontend::Engine;
using strata_frontend::EngineLine;
using strata_frontend::StartFailure;

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

// the error types strata_context.cpp passes (llama.cpp's error_type); any two distinct values do here
enum { TEST_ERROR_SERVER = 1, TEST_ERROR_UNAVAILABLE = 2 };

constexpr int PICTURE_MS = 1500;   // the slow picture step

struct Result {
    enum Kind { BEGIN, TOKEN, ERR, DONE } kind;   // not ERROR: <windows.h> defines it
    std::string text;              // ERR: the message
    int         type = 0;          // ERR: the type
    int64_t     at_ms = 0;         // when the client got it

    Result(Kind k, std::string t = std::string(), int ty = 0) : kind(k), text(std::move(t)), type(ty) {}
};

// queue_results and the HTTP side's reader in one: results are sent from the task side, a client thread takes them
struct Client {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Result> sent;
    std::vector<Result> got;
    bool closed = false;
    std::thread th;

    Client() : th([this] { read_all(); }) {}
    ~Client() { close(); }

    void send(Result r) {
        std::lock_guard<std::mutex> lk(mu);
        sent.push_back(std::move(r));
        cv.notify_all();
    }
    void close() {
        {
            std::lock_guard<std::mutex> lk(mu);
            closed = true;
            cv.notify_all();
        }
        if (th.joinable()) {
            th.join();
        }
    }
    void read_all() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [this] { return closed || !sent.empty(); });
            while (!sent.empty()) {
                Result r = std::move(sent.front());
                sent.pop_front();
                r.at_ms = Engine::now_ms();
                got.push_back(std::move(r));
            }
            if (closed) {
                return;
            }
        }
    }
    std::vector<Result::Kind> kinds() {
        std::vector<Result::Kind> k;
        for (const Result & r : got) {
            k.push_back(r.kind);
        }
        return k;
    }
};

struct Picture {
    bool    fails = false;
    bool    stops_engine = false;   // the engine stops while the picture is encoded
    int64_t start_ms = 0, end_ms = 0;
};

// launch() in strata_context.cpp, with the picture step as above: the check (start_checks), the begin result, the
// picture and the engine's request (start_steps); a failure is sent as an error result. Then, when started, the
// engine's lines are read to DONE and sent on.
static bool launch(Engine & e, bool stream, Picture & pic, Client & c) {
    StartFailure failure;
    const bool started = strata_frontend::start_request(
        stream,
        [&](StartFailure & f) {
            if (!e.alive()) {
                f = {"the engine is not running", TEST_ERROR_UNAVAILABLE};
                return false;
            }
            return true;
        },
        [&] { c.send({Result::BEGIN}); },
        [&](StartFailure & f) {
            pic.start_ms = Engine::now_ms();
            std::this_thread::sleep_for(std::chrono::milliseconds(PICTURE_MS));
            if (pic.stops_engine) {
                e.quit();
            }
            pic.end_ms = Engine::now_ms();
            if (pic.fails) {
                f = {"picture 1: the encoder failed", TEST_ERROR_SERVER};
                return false;
            }
            if (!e.send_request("GEN 8", {5, 6, 7})) {
                f = {"the engine is not running", TEST_ERROR_UNAVAILABLE};
                return false;
            }
            return true;
        },
        failure);
    if (!started) {
        c.send({Result::ERR, failure.message, failure.type});
        return false;
    }
    EngineLine line;
    const int64_t deadline = Engine::now_ms() + 5000;
    while (Engine::now_ms() < deadline) {
        if (!e.next_line(line, 50)) {
            continue;
        }
        if (line.kind == EngineLine::TOKEN) {
            c.send({Result::TOKEN, std::to_string(line.token)});
        } else if (line.kind == EngineLine::DONE) {
            c.send({Result::DONE});
            return true;
        } else if (line.kind == EngineLine::ERR || line.kind == EngineLine::EOF_) {
            break;
        }
    }
    std::fprintf(stderr, "FAIL: no DONE from the engine\n");
    ++failures;
    return true;
}

static bool start_engine(Engine & e, const std::string & fake) {
    std::string err;
    if (!e.start(fake, {fake}, err) || !e.wait_ready(err, 10)) {
        std::fprintf(stderr, "start: %s\n", err.c_str());
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);   // as the front end does (main.cpp): a request to an engine already gone is not fatal
#endif
    if (argc < 2) {
        std::fprintf(stderr, "usage: request_start_test <fake_engine>\n");
        return 2;
    }
    const std::string fake = argv[1];
    using K = Result::Kind;

    // a. streaming, a slow picture: begin while the picture is encoded, then the tokens
    {
        Engine e;
        CHECK(start_engine(e, fake));
        Client c;
        Picture pic;
        CHECK(launch(e, /* stream */ true, pic, c));
        c.close();
        CHECK(!c.got.empty() && c.got.front().kind == K::BEGIN);
        CHECK(pic.end_ms - pic.start_ms >= PICTURE_MS);
        // the client had the begin result before the picture step ended, by most of the pause
        CHECK(!c.got.empty() && c.got.front().at_ms + PICTURE_MS / 2 <= pic.end_ms);
        CHECK((c.kinds() == std::vector<K>{K::BEGIN, K::TOKEN, K::TOKEN, K::TOKEN, K::DONE}));
        e.quit();
    }

    // b. streaming, the picture fails after the pause: begin, then the error
    {
        Engine e;
        CHECK(start_engine(e, fake));
        Client c;
        Picture pic;
        pic.fails = true;
        CHECK(!launch(e, /* stream */ true, pic, c));
        c.close();
        CHECK((c.kinds() == std::vector<K>{K::BEGIN, K::ERR}));
        CHECK(c.got.size() == 2 && c.got[1].text == "picture 1: the encoder failed" && c.got[1].type == TEST_ERROR_SERVER);
        CHECK(c.got.size() == 2 && c.got[0].at_ms + PICTURE_MS / 2 <= pic.end_ms);
        CHECK(c.got.size() == 2 && c.got[1].at_ms >= pic.end_ms);
        e.quit();
    }

    // c. streaming, the engine is not running: the error alone (its own status), no begin result, no picture step
    {
        Engine e;
        CHECK(start_engine(e, fake));
        e.quit();
        CHECK(!e.alive());
        Client c;
        Picture pic;
        CHECK(!launch(e, /* stream */ true, pic, c));
        c.close();
        CHECK((c.kinds() == std::vector<K>{K::ERR}));
        CHECK(c.got.size() == 1 && c.got[0].text == "the engine is not running" && c.got[0].type == TEST_ERROR_UNAVAILABLE);
        CHECK(pic.start_ms == 0);
    }

    // d. not streaming, the picture fails: the error alone
    {
        Engine e;
        CHECK(start_engine(e, fake));
        Client c;
        Picture pic;
        pic.fails = true;
        CHECK(!launch(e, /* stream */ false, pic, c));
        c.close();
        CHECK((c.kinds() == std::vector<K>{K::ERR}));
        CHECK(c.got.size() == 1 && c.got[0].text == "picture 1: the encoder failed");
        e.quit();
    }

    // e. not streaming, a slow picture: no begin result, the tokens
    {
        Engine e;
        CHECK(start_engine(e, fake));
        Client c;
        Picture pic;
        CHECK(launch(e, /* stream */ false, pic, c));
        c.close();
        CHECK((c.kinds() == std::vector<K>{K::TOKEN, K::TOKEN, K::TOKEN, K::DONE}));
        e.quit();
    }

    // f. streaming, the engine stops while the picture is encoded: begin, then the error in the stream
    {
        Engine e;
        CHECK(start_engine(e, fake));
        Client c;
        Picture pic;
        pic.stops_engine = true;
        CHECK(!launch(e, /* stream */ true, pic, c));
        c.close();
        CHECK((c.kinds() == std::vector<K>{K::BEGIN, K::ERR}));
        CHECK(c.got.size() == 2 && c.got[1].text == "the engine is not running" && c.got[1].type == TEST_ERROR_UNAVAILABLE);
        CHECK(c.got.size() == 2 && c.got[0].at_ms + PICTURE_MS / 2 <= pic.end_ms);
    }

    std::printf("request_start_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
