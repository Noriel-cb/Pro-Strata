// Pro-Strata: the log lines for a tool-call parse that fails or drops calls (frontend/server-task.cpp,
// task_result_state::update_chat_msg). No model, no llama.cpp: frontend/tests/parse_drop_log_test.cpp runs it.
//
// llama.cpp's copy printed the whole generated text, thinking included, between === BEGIN === and === END === on every
// one of these warnings; a partial drop repeats on each token while a call is incomplete, so the log grew with the
// square of the reply (a Pump run, 21 November 2026: 514 dumps, 10,251 lines of model text in 22,042 log lines). Here
// each warning is one line with no model text: partial or final, the call counts, what was done, the text's length in
// characters (UTF-8 code points). Partial drops are logged once per request (the first) and counted; the count is on
// the request's final drop line, or on one summary line at its final parse when that parse dropped nothing.
//
// The caller decides nothing: it hands every event to ParseDropLog and logs the line it returns, if any. Requests are
// told apart by a key that stays the same for the request's life (the result state's oai_resp_id, random per state).
#pragma once

#include <cstddef>
#include <mutex>
#include <string>
#include <unordered_map>

namespace strata_frontend {

// The length of a UTF-8 text in code points: the bytes that do not continue a sequence (10xxxxxx). Malformed input
// still gives a number (a stray continuation byte counts as nothing, a lone lead byte as one).
inline size_t utf8_chars(const std::string & text) {
    size_t n = 0;
    for (unsigned char c : text) {
        if ((c & 0xC0) != 0x80) {
            ++n;
        }
    }
    return n;
}

// A parser message on one line: control characters (a newline in an exception text) become spaces.
inline std::string one_line(const char * text) {
    std::string out = text ? text : "";
    for (char & c : out) {
        if (static_cast<unsigned char>(c) < 0x20 || c == 0x7F) {
            c = ' ';
        }
    }
    return out;
}

class ParseDropLog {
public:
    // Requests that had partial drops but never reached their final parse (a client that disconnected mid-stream) stay
    // in the table; past this many it is emptied. A request still running when that happens logs its next partial drop
    // again and its count restarts.
    static constexpr size_t MAX_TRACKED = 1024;

    // The parse threw. what: the exception's text. One line, no model text.
    static std::string failed(const char * what, const std::string & text) {
        return "chat parse failed (" + one_line(what) + "); returning the raw text as content (" +
               std::to_string(utf8_chars(text)) + " chars)";
    }

    // A re-parse found fewer tool calls (from -> to) than the previous one. Returns the line to log, or "" when nothing
    // is to be logged (a partial drop after the request's first). A final drop ends the request here.
    std::string drop(const std::string & request, bool partial, size_t from, size_t to, const std::string & text) {
        std::lock_guard<std::mutex> lock(mu_);
        if (partial) {
            if (partial_.size() >= MAX_TRACKED && partial_.find(request) == partial_.end()) {
                partial_.clear();
            }
            const size_t n = ++partial_[request];
            if (n > 1) {
                return "";
            }
            return "partial chat parse dropped from " + std::to_string(from) + " to " + std::to_string(to) +
                   " tool calls; holding the delta (" + std::to_string(utf8_chars(text)) +
                   " chars; further partial drops in this request are counted, not logged)";
        }
        const size_t n = take(request);
        return "final chat parse dropped from " + std::to_string(from) + " to " + std::to_string(to) +
               " tool calls; keeping the streamed calls (" + std::to_string(utf8_chars(text)) + " chars; " +
               std::to_string(n) + " partial drops in this request)";
    }

    // The request's final parse, which dropped nothing. Returns the summary line when the request had partial drops,
    // else "". Ends the request.
    std::string final_parse(const std::string & request, const std::string & text) {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t n = take(request);
        if (n == 0) {
            return "";
        }
        return std::to_string(n) + " partial chat parse drops in this request; the final parse dropped none (" +
               std::to_string(utf8_chars(text)) + " chars)";
    }

    // requests with partial drops not yet ended (the test's view)
    size_t tracked() const {
        std::lock_guard<std::mutex> lock(mu_);
        return partial_.size();
    }

private:
    size_t take(const std::string & request) {   // mu_ held
        auto it = partial_.find(request);
        if (it == partial_.end()) {
            return 0;
        }
        const size_t n = it->second;
        partial_.erase(it);
        return n;
    }

    mutable std::mutex mu_;
    std::unordered_map<std::string, size_t> partial_;
};

}  // namespace strata_frontend
