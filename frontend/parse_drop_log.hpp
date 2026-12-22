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
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace strata_frontend {

// Thread-local handoff from common_chat_peg_parse (frontend/chat.cpp) to task_result_state::update_chat_msg
// (frontend/server-task.cpp) without changing the submodule's common/chat.h signatures.
struct PegParseTail {
    bool   is_peg            = false; // true when common_chat_peg_parse ran
    bool   parse_failed      = false; // true when parser.parse(ctx) returned FAIL (partial fallback)
    bool   has_trailing      = false;
    size_t tail_offset       = 0;     // byte offset into `input` (excluding generation_prompt) where result.end stopped
    size_t completed_tools   = 0;     // count of cleanly closed/committed tool calls in the AST
    bool   has_inflight_tool = false; // true while an unclosed tool call (or its opener) is in-flight
    size_t committed_end     = 0;     // byte offset into `input` of the end of committed (non-inflight) AST nodes
};

inline PegParseTail & last_peg_parse_tail() {
    thread_local PegParseTail tail;
    return tail;
}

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

    // Text mode: latched once per request when the chat reader cannot follow the reply.
    // Returns true if this request is already latched in text mode.
    bool in_text_mode(const std::string & request) const {
        std::lock_guard<std::mutex> lock(mu_);
        return text_mode_.find(request) != text_mode_.end();
    }

    // Latch text mode for this request and return the one-line log message (no model text),
    // or "" if this request was already in text mode.
    std::string enter_text_mode(const std::string & request, const char * trigger, const std::string & text) {
        std::lock_guard<std::mutex> lock(mu_);
        if (text_mode_.find(request) != text_mode_.end()) {
            return "";
        }
        while (text_mode_.size() >= MAX_TRACKED && !text_mode_order_.empty()) {
            const std::string oldest = std::move(text_mode_order_.front());
            text_mode_order_.pop_front();
            text_mode_.erase(oldest);
        }
        if (text_mode_.size() >= MAX_TRACKED) {
            text_mode_.clear();
            text_mode_order_.clear();
        }
        text_mode_.insert(request);
        text_mode_order_.push_back(request);
        if (text_mode_order_.size() > MAX_TRACKED * 2) {
            while (!text_mode_order_.empty() && text_mode_.find(text_mode_order_.front()) == text_mode_.end()) {
                text_mode_order_.pop_front();
            }
        }
        partial_.erase(request);
        return "chat parse switched to text mode (" + one_line(trigger) + "); streaming remaining output as content (" +
               std::to_string(utf8_chars(text)) + " chars)";
    }

    // Byte offset into generated_text up to which output has been cleanly committed (everything
    // after this offset is the raw buffer of an in-flight tool call or partial delimiter).
    size_t committed_end(const std::string & request) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = committed_end_.find(request);
        return it == committed_end_.end() ? 0 : it->second;
    }

    void set_committed_end(const std::string & request, size_t offset) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = committed_end_.find(request);
        if (it == committed_end_.end()) {
            while (committed_end_.size() >= MAX_TRACKED && !committed_end_order_.empty()) {
                const std::string oldest = std::move(committed_end_order_.front());
                committed_end_order_.pop_front();
                committed_end_.erase(oldest);
            }
            if (committed_end_.size() >= MAX_TRACKED) {
                committed_end_.clear();
                committed_end_order_.clear();
            }
            committed_end_.emplace(request, offset);
            committed_end_order_.push_back(request);
            if (committed_end_order_.size() > MAX_TRACKED * 2) {
                while (!committed_end_order_.empty() &&
                       committed_end_.find(committed_end_order_.front()) == committed_end_.end()) {
                    committed_end_order_.pop_front();
                }
            }
        } else if (offset > it->second) {
            it->second = offset;
        }
    }

    // Clear per-request text-mode and buffer state when the request finishes (!is_partial).
    void finish_text_mode(const std::string & request) {
        std::lock_guard<std::mutex> lock(mu_);
        text_mode_.erase(request);
        partial_.erase(request);
        committed_end_.erase(request);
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
    std::unordered_set<std::string> text_mode_;
    std::deque<std::string> text_mode_order_;
    std::unordered_map<std::string, size_t> committed_end_;
    std::deque<std::string> committed_end_order_;
};

}  // namespace strata_frontend
