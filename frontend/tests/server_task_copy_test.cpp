// Pro-Strata: frontend/server-task.cpp is a copy of the submodule's tools/server/server-task.cpp with only its marked
// blocks changed. This test fails when the copy, with the upstream lines of each block restored, differs from the
// submodule's file anywhere (a pin bump that changes server-task.cpp, or an edit outside a block), and when a log call
// in the copy still prints the generated text. No model, no llama.cpp.
//
//   c++ -std=c++20 frontend/tests/server_task_copy_test.cpp -o server_task_copy_test &&
//   ./server_task_copy_test frontend/server-task.cpp third_party/llama.cpp/tools/server/server-task.cpp
//
// A marked block is the lines from one starting "// PRO-STRATA BEGIN" to the next "// PRO-STRATA END"; inside it, a
// line "//~ X" is the upstream line X it replaces, and every other line is Pro-Strata's.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static bool read_file(const char * path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

// every "\r\n" made "\n". Git for Windows' installer sets core.autocrlf=true system-wide, and the submodule takes it
// (the repo's own config does not reach a submodule), so on Windows the submodule's server-task.cpp is checked out with
// CRLF while the copy is LF: the same file, compared as line ends. Every other byte is still compared.
static void lf_only(std::string & text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
            continue;
        }
        out.push_back(text[i]);
    }
    text.swap(out);
}

// split on '\n'; a text ending in '\n' gives a last empty element, so joining with '\n' gives the text back exactly
static std::vector<std::string> split_lines(const std::string & text) {
    std::vector<std::string> lines;
    size_t start = 0;
    while (true) {
        const size_t nl = text.find('\n', start);
        if (nl == std::string::npos) {
            lines.push_back(text.substr(start));
            return lines;
        }
        lines.push_back(text.substr(start, nl - start));
        start = nl + 1;
    }
}

static bool starts_with(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <frontend/server-task.cpp> <submodule tools/server/server-task.cpp>\n", argv[0]);
        return 2;
    }
    std::string copy_text;
    std::string upstream_text;
    if (!read_file(argv[1], copy_text) || !read_file(argv[2], upstream_text)) {
        std::fprintf(stderr, "FAIL: cannot read %s or %s\n", argv[1], argv[2]);
        return 1;
    }
    lf_only(copy_text);
    lf_only(upstream_text);

    int failures = 0;
    const std::vector<std::string> copy = split_lines(copy_text);
    std::vector<std::string> restored;      // the copy with each block's upstream lines put back
    std::vector<std::string> ours;          // Pro-Strata's own lines: outside blocks, and inside them but not "//~ "
    bool in_block = false;
    size_t block_start = 0;
    size_t blocks = 0;
    for (size_t i = 0; i < copy.size(); ++i) {
        const std::string & line = copy[i];
        if (starts_with(line, "// PRO-STRATA BEGIN")) {
            if (in_block) {
                std::fprintf(stderr, "FAIL %s:%zu: PRO-STRATA BEGIN inside the block opened at line %zu\n", argv[1], i + 1,
                             block_start + 1);
                ++failures;
            }
            in_block = true;
            block_start = i;
            ++blocks;
            continue;
        }
        if (starts_with(line, "// PRO-STRATA END")) {
            if (!in_block) {
                std::fprintf(stderr, "FAIL %s:%zu: PRO-STRATA END without a BEGIN\n", argv[1], i + 1);
                ++failures;
            }
            in_block = false;
            continue;
        }
        if (in_block) {
            if (line == "//~") {
                restored.push_back("");
            } else if (starts_with(line, "//~ ")) {
                restored.push_back(line.substr(4));
            } else {
                ours.push_back(line);
            }
        } else {
            restored.push_back(line);
            ours.push_back(line);
        }
    }
    if (in_block) {
        std::fprintf(stderr, "FAIL %s:%zu: PRO-STRATA BEGIN never ended\n", argv[1], block_start + 1);
        ++failures;
    }
    if (blocks == 0) {
        std::fprintf(stderr, "FAIL %s: no PRO-STRATA block (is this the copy?)\n", argv[1]);
        ++failures;
    }

    // 1. the copy, restored, is the submodule's file, byte for byte but for CRLF line ends (lf_only)
    const std::vector<std::string> upstream = split_lines(upstream_text);
    const size_t n = restored.size() < upstream.size() ? restored.size() : upstream.size();
    size_t first_diff = n;
    for (size_t i = 0; i < n; ++i) {
        if (restored[i] != upstream[i]) {
            first_diff = i;
            break;
        }
    }
    if (first_diff < n || restored.size() != upstream.size()) {
        std::fprintf(stderr, "FAIL: %s with its marked blocks restored differs from %s at upstream line %zu\n", argv[1],
                     argv[2], first_diff + 1);
        if (first_diff < n) {
            std::fprintf(stderr, "  copy:     %s\n  upstream: %s\n", restored[first_diff].c_str(),
                         upstream[first_diff].c_str());
        } else {
            std::fprintf(stderr, "  copy has %zu lines restored, upstream %zu\n", restored.size(), upstream.size());
        }
        ++failures;
    }

    // 2. no code line of the copy's own prints the generated text or the old BEGIN/END dump (comments, such as upstream's
    //    commented-out SRV_DBG of the text, are not compiled)
    for (const std::string & line : ours) {
        const size_t code = line.find_first_not_of(" \t");
        if (code == std::string::npos || line.compare(code, 2, "//") == 0) {
            continue;
        }
        if (line.find("=== BEGIN ===") != std::string::npos || line.find("generated_text.c_str()") != std::string::npos) {
            std::fprintf(stderr, "FAIL %s: a line still prints the model's text: %s\n", argv[1], line.c_str());
            ++failures;
        }
    }

    if (failures) {
        std::fprintf(stderr, "server_task_copy_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("server_task_copy_test: OK (%zu marked blocks, %zu upstream lines match)\n", blocks, upstream.size());
    return 0;
}
