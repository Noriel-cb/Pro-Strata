// Pro-Strata: frontend/parse_drop_log.hpp, the log lines for a tool-call parse that fails or drops calls. No model, no
// llama.cpp.
//
//   c++ -std=c++20 -I frontend frontend/tests/parse_drop_log_test.cpp -o parse_drop_log_test && ./parse_drop_log_test
//
// Cases:
//   1. no line holds the model's text (a sentinel in it, thinking included); each is one line; the length is in
//      characters (UTF-8 code points), not bytes
//   2. partial drops: only the first of a request is logged; the count is on its final drop line
//   3. partial drops, then a final parse that drops nothing: one summary line with the count; none without partials
//   4. two requests at once are counted apart; a request ended starts fresh
//   5. a parser message with newlines stays on one line
//   6. requests that never end are bounded (MAX_TRACKED)
#include "parse_drop_log.hpp"

#include <cstdio>
#include <string>

using strata_frontend::ParseDropLog;

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static const std::string SENTINEL = "ZQX-model-text-7731";
// a reply as the model writes it: thinking, content, an unfinished call; 2-byte and 3-byte characters in it
static const std::string TEXT = "<think>\nplan: " + SENTINEL + " caf\xC3\xA9 \xE2\x82\xAC\n</think>\n"
                                "<tool_call>\n<function=write>\n<parameter=path>\n" + SENTINEL + "\n";

static bool clean(const std::string & line) {
    return line.find(SENTINEL) == std::string::npos && line.find("<think>") == std::string::npos &&
           line.find("<tool_call>") == std::string::npos && line.find("=== BEGIN ===") == std::string::npos &&
           line.find('\n') == std::string::npos && line.find('\r') == std::string::npos;
}

static bool has(const std::string & line, const std::string & part) {
    return line.find(part) != std::string::npos;
}

int main() {
    const size_t bytes = TEXT.size();
    const size_t chars = strata_frontend::utf8_chars(TEXT);
    CHECK(chars == bytes - 3);   // é is 2 bytes, € is 3: one and two continuation bytes
    const std::string chars_s = "(" + std::to_string(chars) + " chars";

    // 1.
    {
        ParseDropLog log;
        const std::string failed = ParseDropLog::failed("The model produced output that does not match the expected "
                                                        "peg-native format", TEXT);
        CHECK(clean(failed));
        CHECK(has(failed, "chat parse failed (The model produced output that does not match the expected peg-native "
                          "format); returning the raw text as content"));
        CHECK(has(failed, chars_s));
        const std::string partial = log.drop("req-a", true, 2, 1, TEXT);
        CHECK(clean(partial));
        CHECK(has(partial, "partial chat parse dropped from 2 to 1 tool calls; holding the delta"));
        CHECK(has(partial, chars_s));
        const std::string final_line = log.drop("req-a", false, 2, 0, TEXT);
        CHECK(clean(final_line));
        CHECK(has(final_line, "final chat parse dropped from 2 to 0 tool calls; keeping the streamed calls"));
        CHECK(has(final_line, chars_s));
    }
    // 2.
    {
        ParseDropLog log;
        std::string text;
        int logged = 0;
        for (int i = 0; i < 50; ++i) {            // the text grows each token, as in a stream
            text += "tok ";
            if (!log.drop("req-b", true, 1, 0, text).empty()) {
                ++logged;
            }
        }
        CHECK(logged == 1);
        CHECK(log.tracked() == 1);
        const std::string final_line = log.drop("req-b", false, 1, 0, text);
        CHECK(has(final_line, "50 partial drops in this request"));
        CHECK(log.tracked() == 0);
        CHECK(log.final_parse("req-b", text).empty());          // already ended
    }
    // 3.
    {
        ParseDropLog log;
        CHECK(!log.drop("req-c", true, 1, 0, TEXT).empty());
        CHECK(log.drop("req-c", true, 1, 0, TEXT).empty());
        CHECK(log.drop("req-c", true, 1, 0, TEXT).empty());
        const std::string summary = log.final_parse("req-c", TEXT);
        CHECK(clean(summary));
        CHECK(has(summary, "3 partial chat parse drops in this request; the final parse dropped none"));
        CHECK(has(summary, chars_s));
        CHECK(log.tracked() == 0);
        CHECK(log.final_parse("req-d", TEXT).empty());          // no partial drops: no line
        const std::string final_only = log.drop("req-e", false, 1, 0, TEXT);
        CHECK(has(final_only, "0 partial drops in this request"));
    }
    // 4.
    {
        ParseDropLog log;
        CHECK(!log.drop("req-f", true, 1, 0, TEXT).empty());
        CHECK(!log.drop("req-g", true, 1, 0, TEXT).empty());    // a second request logs its own first
        CHECK(log.drop("req-f", true, 1, 0, TEXT).empty());
        CHECK(log.drop("req-g", true, 1, 0, TEXT).empty());
        CHECK(log.drop("req-g", true, 1, 0, TEXT).empty());
        CHECK(has(log.final_parse("req-f", TEXT), "2 partial chat parse drops"));
        CHECK(has(log.final_parse("req-g", TEXT), "3 partial chat parse drops"));
        CHECK(!log.drop("req-f", true, 1, 0, TEXT).empty());    // same key after its end: a new request
    }
    // 5.
    {
        const std::string failed = ParseDropLog::failed("line one\nline two\r\tend", TEXT);
        CHECK(clean(failed));
        CHECK(has(failed, "(line one line two  end)"));
        CHECK(has(ParseDropLog::failed(nullptr, TEXT), "chat parse failed ()"));
    }
    // 6.
    {
        ParseDropLog log;
        for (size_t i = 0; i < ParseDropLog::MAX_TRACKED; ++i) {
            log.drop("lost-" + std::to_string(i), true, 1, 0, TEXT);
        }
        CHECK(log.tracked() == ParseDropLog::MAX_TRACKED);
        CHECK(log.drop("lost-0", true, 1, 0, TEXT).empty());    // a known request does not empty the table
        CHECK(log.tracked() == ParseDropLog::MAX_TRACKED);
        CHECK(!log.drop("one-more", true, 1, 0, TEXT).empty());
        CHECK(log.tracked() == 1);
    }

    if (failures) {
        std::fprintf(stderr, "parse_drop_log_test: %d of %d checks failed\n", failures, checks);
        return 1;
    }
    std::printf("parse_drop_log_test: %d checks passed\n", checks);
    return 0;
}
