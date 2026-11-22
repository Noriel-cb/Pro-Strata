// UnbiasedStrata: a picture in an Inkling chat gets a message block of its own.
//
// Inkling's template makes one block per content part, but this llama.cpp pin's chat code hands a message's parts to
// it as one text, with the picture's media marker inside: <header><|content_text|>{marker}text<|end_message|>. Hugging
// Face's processor, llama.cpp main (common/parsers/inkling.cpp, inkling_split_media, PR 32381) and Unsloth's build give
// the picture its own block instead: <header>{marker}<|end_message|><header><|content_text|>text<|end_message|>, where
// mtmd opens the picture's block with <|content_image|> (frontend/mtmd/mtmd.cpp). This does the same on the rendered
// prompt, for the server's own marker only (random per process, get_media_marker()), so text that merely looks like a
// marker is left alone. Run before literals.hpp unmarks control-token texts, so every <|content_text|> and
// <|end_message|> it reads is the template's own.
//
// Header-only and free of llama.cpp, so frontend/tests/inkling_media_test.cpp runs it without a model.
#pragma once

#include <cstddef>
#include <string>

namespace strata_frontend {

// Splits each text block that holds `marker` around it; returns how many markers it moved into blocks of their own.
inline size_t inkling_split_media(std::string & prompt, const std::string & marker) {
    static const std::string TEXT = "<|content_text|>";
    static const std::string END  = "<|end_message|>";
    static const std::string HEAD = "<|message_";
    if (marker.empty()) {
        return 0;
    }
    std::string out;
    size_t moved = 0;
    size_t pos   = 0;
    while (true) {
        const size_t m = prompt.find(marker, pos);
        if (m == std::string::npos) {
            break;
        }
        // the text block around the marker: its <|content_text|> before it with no <|end_message|> between, its
        // <|end_message|> after it, and the block's header (from the last "<|message_" before <|content_text|>)
        const size_t t = prompt.rfind(TEXT, m);
        const size_t e = prompt.find(END, m);
        const size_t h = t == std::string::npos ? std::string::npos : prompt.rfind(HEAD, t);
        const bool in_block = t != std::string::npos && t >= pos && e != std::string::npos && h != std::string::npos &&
                              prompt.find(END, t) > m && prompt.find(END, h) > t;
        if (!in_block) {
            out.append(prompt, pos, m + marker.size() - pos);
            pos = m + marker.size();
            continue;
        }
        const std::string header = prompt.substr(h, t - h);
        out.append(prompt, pos, t - pos);
        std::string rest = prompt.substr(t + TEXT.size(), e - t - TEXT.size());
        for (bool first = true; !rest.empty(); first = false) {
            const bool   is_media = rest.compare(0, marker.size(), marker) == 0;
            const size_t next     = rest.find(marker);
            const size_t len      = is_media ? marker.size() : (next == std::string::npos ? rest.size() : next);
            if (!first) {
                out += END + header + (is_media ? "" : TEXT);
            } else if (!is_media) {
                out += TEXT;   // a picture's block is opened by mtmd (<|content_image|>)
            }
            moved += is_media ? 1 : 0;
            out.append(rest, 0, len);
            rest.erase(0, len);
        }
        out += END;
        pos = e + END.size();
    }
    if (moved == 0) {
        return 0;
    }
    out.append(prompt, pos, std::string::npos);
    prompt.swap(out);
    return moved;
}

} // namespace strata_frontend
