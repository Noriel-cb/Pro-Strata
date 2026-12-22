// UnbiasedStrata: frontend/picture_placeholder.hpp without a model.
//
//   c++ -std=c++20 -I frontend frontend/tests/picture_placeholder_test.cpp -o picture_placeholder_test && ./picture_placeholder_test
//
// Cases:
//   1. qwen: <|image_pad|> is one token and is taken, whatever the architecture says
//   2. gemma4: no <|image_pad|>; <|image|> (one control token) is taken, by its id
//   3. an architecture with neither is refused, the message naming it
//   4. gemma4 whose <|image|> is not a control token is refused; so is one that is several tokens
//   5. the table: gemma4 -> <|image|>, inkling2 -> <|unused_200054|>; qwen35moe and an empty name have no entry
#include "picture_placeholder.hpp"

#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

using strata_frontend::PicturePlaceholder;
using strata_frontend::choose_picture_placeholder;
using strata_frontend::picture_placeholder_of;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

// A vocabulary as far as the choice needs one: the added tokens it matches whole, and which of them are control
// tokens. Any other text comes out as one id per byte (an ordinary tokenizer splits "<|image_pad|>" into several).
struct Vocab {
    std::map<std::string, int32_t> added;
    std::set<int32_t> control;

    std::vector<int32_t> tokenize(const std::string & text) const {
        const auto it = added.find(text);
        if (it != added.end()) return {it->second};
        std::vector<int32_t> ids;
        for (unsigned char c : text) ids.push_back((int32_t) c);
        return ids;
    }

    PicturePlaceholder choose(const std::string & arch) const {
        return choose_picture_placeholder(
            arch, [this](const std::string & t) { return tokenize(t); }, [this](int32_t id) { return control.count(id) != 0; });
    }
};

// a Qwen-style vocabulary's picture tokens (the ids are made up; only which token is which matters here)
static Vocab qwen() {
    Vocab v;
    v.added   = {{"<|vision_start|>", 248053}, {"<|vision_end|>", 248054}, {"<|image_pad|>", 248056}};
    v.control = {248053, 248054, 248056};
    return v;
}

// Unsloth's gemma-4-26B-A4B-it GGUF: <|image|> 258880 (type 3, control), <|image> 255999, <image|> 258882
static Vocab gemma4() {
    Vocab v;
    v.added   = {{"<|image|>", 258880}, {"<|image>", 255999}, {"<image|>", 258882}};
    v.control = {258880, 255999, 258882};
    return v;
}

int main() {
    // 1. qwen keeps <|image_pad|>
    {
        const PicturePlaceholder p = qwen().choose("qwen35moe");
        CHECK(p.ok);
        CHECK(p.id == 248056);
        CHECK(p.text == "<|image_pad|>");
        CHECK(p.err.empty());
        // <|image_pad|> wins over the table: a vocabulary with both, under gemma4, still takes <|image_pad|>
        Vocab both = gemma4();
        both.added["<|image_pad|>"] = 7;
        const PicturePlaceholder b = both.choose("gemma4");
        CHECK(b.ok && b.id == 7 && b.text == "<|image_pad|>");
    }
    // 2. gemma4 gets <|image|>
    {
        const PicturePlaceholder p = gemma4().choose("gemma4");
        CHECK(p.ok);
        CHECK(p.id == 258880);
        CHECK(p.text == "<|image|>");
        CHECK(p.err.empty());
    }
    // 3. an architecture with neither token, and one the table does not know, is refused, named
    {
        const PicturePlaceholder p = Vocab{}.choose("llama");
        CHECK(!p.ok);
        CHECK(p.id == -1);
        CHECK(p.err.find("\"llama\"") != std::string::npos);
        CHECK(p.err.find("<|image_pad|>") != std::string::npos);
        // a gemma4 vocabulary under another name is not guessed at
        const PicturePlaceholder q = gemma4().choose("gemma3");
        CHECK(!q.ok);
        CHECK(q.err.find("\"gemma3\"") != std::string::npos);
    }
    // 4. a match that is not one control token is refused
    {
        Vocab v = gemma4();
        v.control.erase(258880);   // <|image|> as an ordinary added token
        const PicturePlaceholder p = v.choose("gemma4");
        CHECK(!p.ok);
        CHECK(p.id == -1);
        CHECK(p.err.find("control token") != std::string::npos);
        CHECK(p.err.find("\"gemma4\"") != std::string::npos);
        CHECK(p.err.find("258880") != std::string::npos);

        Vocab w = gemma4();
        w.added.erase("<|image|>");   // <|image|> not in the vocabulary: 9 byte tokens
        const PicturePlaceholder q = w.choose("gemma4");
        CHECK(!q.ok);
        CHECK(q.err.find("one token") != std::string::npos);
        CHECK(q.err.find("9 tokens") != std::string::npos);
    }
    // 5. the table
    {
        CHECK(picture_placeholder_of("gemma4") != nullptr && std::string(picture_placeholder_of("gemma4")) == "<|image|>");
        CHECK(picture_placeholder_of("inkling2") != nullptr &&
              std::string(picture_placeholder_of("inkling2")) == "<|unused_200054|>");
        // mainline llama.cpp's layout of the same model (Unsloth's root files since 23 November 2026)
        CHECK(picture_placeholder_of("inkling2_loop") != nullptr &&
              std::string(picture_placeholder_of("inkling2_loop")) == "<|unused_200054|>");
        CHECK(picture_placeholder_of("nemochonk") != nullptr &&
              std::string(picture_placeholder_of("nemochonk")) == "[IMG]");
        CHECK(picture_placeholder_of("qwen35moe") == nullptr);
        CHECK(picture_placeholder_of("") == nullptr);
        CHECK(picture_placeholder_of("Gemma4") == nullptr);   // general.architecture is lower case; no folding
    }

    if (failures == 0) {
        std::printf("picture_placeholder_test: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "picture_placeholder_test: %d failure(s)\n", failures);
    return 1;
}
