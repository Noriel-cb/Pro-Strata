// UnbiasedStrata: the token that stands for a picture's rows in the ids the engine reads.
//
// The front end replaces each picture's place in the ids with a run of one token, a row each, and names that token on
// the GENI line (image_pad=<id>); the engine puts the rows at those runs (src/poly/main.cpp take_pictures). Qwen's
// vocabulary has <|image_pad|> for this, and it is tried first, exactly as before. Other families have no such
// token: mtmd hands Gemma 4's rows over without a placeholder (third_party/llama.cpp/tools/mtmd/mtmd.cpp, the
// PROJECTOR_TYPE_GEMMA4V case: "<|image>" + rows + "<image|>"), so the front end picks the run token from a table keyed
// on general.architecture. A token from the table must be one control token: a control token's text inside a message
// is text (literals.hpp), so no typed text can become a picture's place.
//
// Header-only and free of llama.cpp (the vocabulary comes in as two functions), so
// frontend/tests/picture_placeholder_test.cpp runs it without a model.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata_frontend {

struct PicturePlaceholder {
    bool        ok = false;
    int32_t     id = -1;   // the run token's id, when ok
    std::string text;      // its text, when ok
    std::string err;       // why not, when not ok
};

// Qwen's picture placeholder, tried before the table
inline const char * qwen_image_pad() {
    return "<|image_pad|>";
}

// The run token of an architecture whose vocabulary has no <|image_pad|>, or nullptr when the front end does not
// know one. gemma4: <|image|>, the soft token of Hugging Face's Gemma 4 processor (id 258880 in Unsloth's
// gemma-4-26B-A4B-it GGUF, a control token). inkling2: <|unused_200054|>, the placeholder Hugging Face's Inkling 2
// template puts after <|content_image|> (id 200054 in Unsloth's Inkling-2-Mini GGUFs, a control token).
inline const char * picture_placeholder_of(const std::string & arch) {
    struct Entry {
        const char * arch;
        const char * text;
    };
    static const Entry table[] = {
        {"gemma4", "<|image|>"},
        {"inkling2", "<|unused_200054|>"},
        {"inkling2_loop", "<|unused_200054|>"},   // the same model in mainline llama.cpp's layout
        {"nemochonk", "[IMG]"},                  // Mistral 5 / Pixtral image placeholder (token 10, control)
    };
    for (const Entry & e : table) {
        if (arch == e.arch) return e.text;
    }
    return nullptr;
}

// The run token for a model. tokenize(text) gives the ids of text with special tokens parsed (common_tokenize(vocab,
// text, false, true)); is_control(id) says whether the vocabulary marks id as a control token.
// <|image_pad|> as one id is taken as it always was. Otherwise the architecture's table entry must be exactly one id,
// and a control token.
template <class Tokenize, class IsControl>
PicturePlaceholder choose_picture_placeholder(const std::string & arch, Tokenize && tokenize, IsControl && is_control) {
    PicturePlaceholder r;
    {
        const std::vector<int32_t> pad = tokenize(std::string(qwen_image_pad()));
        if (pad.size() == 1) {
            r.ok   = true;
            r.id   = pad[0];
            r.text = qwen_image_pad();
            return r;
        }
    }
    const char * text = picture_placeholder_of(arch);
    if (text == nullptr) {
        r.err = "the model has no <|image_pad|> token and pictures are not supported for the \"" + arch +
                "\" architecture yet (known: the Qwen family, gemma4, inkling2, nemochonk)";
        return r;
    }
    const std::vector<int32_t> ids = tokenize(std::string(text));
    if (ids.size() != 1) {
        r.err = "pictures on the \"" + arch + "\" architecture need " + text + " as one token; this model's vocabulary makes it " +
                std::to_string(ids.size()) + " tokens";
        return r;
    }
    if (!is_control(ids[0])) {
        r.err = "pictures on the \"" + arch + "\" architecture need " + text + " as a control token; in this model's vocabulary token " +
                std::to_string(ids[0]) + " is not one";
        return r;
    }
    r.ok   = true;
    r.id   = ids[0];
    r.text = text;
    return r;
}

} // namespace strata_frontend
