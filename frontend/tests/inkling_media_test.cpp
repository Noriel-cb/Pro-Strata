// UnbiasedStrata: frontend/inkling_media.hpp without a model.
//
//   c++ -std=c++20 -I frontend frontend/tests/inkling_media_test.cpp -o inkling_media_test && ./inkling_media_test
//
// Cases:
//   1. a picture before the text (one user turn [picture, question]): the layout Unsloth's build gives
//   2. a picture after the text, and one between two texts
//   3. two pictures in one block, and pictures in two turns
//   4. no marker, an empty marker, and text that looks like a marker but is not the server's: unchanged
//   5. a marker outside any text block (the template's own text): unchanged
#include "inkling_media.hpp"

#include <cstdio>
#include <string>

static int failures = 0;

static void expect(const char * name, std::string prompt, const std::string & marker, const std::string & want, size_t want_n) {
    const size_t n = strata_frontend::inkling_split_media(prompt, marker);
    if (prompt != want || n != want_n) {
        std::fprintf(stderr, "FAIL %s: moved %zu (want %zu)\n  got:  %s\n  want: %s\n", name, n, want_n, prompt.c_str(), want.c_str());
        ++failures;
    }
}

int main() {
    const std::string M = "<__media_abc123__>";
    const std::string SYS = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";
    // 1. as Unsloth's /apply-template gives it: <|message_user|>{marker}<|end_message|><|message_user|><|content_text|>...
    expect("picture first", SYS + "<|message_user|><|content_text|>" + M + "Describe the shapes.<|end_message|>", M,
           SYS + "<|message_user|>" + M + "<|end_message|><|message_user|><|content_text|>Describe the shapes.<|end_message|>", 1);
    // 2.
    expect("picture last", "<|message_user|><|content_text|>What is this?" + M + "<|end_message|>", M,
           "<|message_user|><|content_text|>What is this?<|end_message|><|message_user|>" + M + "<|end_message|>", 1);
    expect("picture between", "<|message_user|><|content_text|>A" + M + "B<|end_message|>", M,
           "<|message_user|><|content_text|>A<|end_message|><|message_user|>" + M +
           "<|end_message|><|message_user|><|content_text|>B<|end_message|>", 1);
    // 3.
    expect("two pictures", "<|message_user|><|content_text|>" + M + M + "x<|end_message|>", M,
           "<|message_user|>" + M + "<|end_message|><|message_user|>" + M +
           "<|end_message|><|message_user|><|content_text|>x<|end_message|>", 2);
    expect("two turns", "<|message_user|><|content_text|>" + M + "a<|end_message|><|message_model|><|content_text|>b<|end_message|>"
           "<|message_tool|><|content_text|>" + M + "<|end_message|>", M,
           "<|message_user|>" + M + "<|end_message|><|message_user|><|content_text|>a<|end_message|><|message_model|><|content_text|>b"
           "<|end_message|><|message_tool|>" + M + "<|end_message|>", 2);
    // 4.
    const std::string plain = "<|message_user|><|content_text|>hello<|end_message|>";
    expect("no marker", plain, M, plain, 0);
    expect("empty marker", plain, "", plain, 0);
    const std::string fake = "<|message_user|><|content_text|><__media_typed__>hi<|end_message|>";
    expect("not the server's marker", fake, M, fake, 0);
    // 5.
    const std::string outside = "<|message_user|>" + M + "<|end_message|>";
    expect("outside a text block", outside, M, outside, 0);

    if (failures == 0) {
        std::printf("inkling_media_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "inkling_media_test: %d failure(s)\n", failures);
    return 1;
}
