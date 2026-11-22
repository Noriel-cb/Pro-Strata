// Pro-Strata: frontend/chat.cpp and frontend/jinja-value.cpp are copies of the submodule's common/chat.cpp and
// common/jinja/value.cpp with only their marked blocks changed (Inkling 2's chat format, UPSTREAM.md). This test fails
// when a copy, with the upstream lines of each block restored, differs from the submodule's file anywhere (a pin bump
// that changes the file, or an edit outside a block). The same rules as server_task_copy_test, which also checks that
// copy's log lines; no model, no llama.cpp.
//
//   c++ -std=c++20 frontend/tests/upstream_copy_test.cpp -o upstream_copy_test &&
//   ./upstream_copy_test frontend/chat.cpp third_party/llama.cpp/common/chat.cpp \
//                        frontend/jinja-value.cpp third_party/llama.cpp/common/jinja/value.cpp
//
// A marked block is the lines from one starting "// PRO-STRATA BEGIN" to the next "// PRO-STRATA END"; inside it, a
// line "//~ X" is the upstream line X it replaces ("//~" alone an empty one), and every other line is Pro-Strata's.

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

// every "\r\n" made "\n": on Windows the submodule is checked out with CRLF (core.autocrlf, see server_task_copy_test)
// while the copies are LF. Every other byte is still compared.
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

// one copy against its upstream file; returns the number of failures
static int check(const char * copy_path, const char * upstream_path) {
    std::string copy_text;
    std::string upstream_text;
    if (!read_file(copy_path, copy_text) || !read_file(upstream_path, upstream_text)) {
        std::fprintf(stderr, "FAIL: cannot read %s or %s\n", copy_path, upstream_path);
        return 1;
    }
    lf_only(copy_text);
    lf_only(upstream_text);

    int failures = 0;
    const std::vector<std::string> copy = split_lines(copy_text);
    std::vector<std::string> restored;  // the copy with each block's upstream lines put back
    bool in_block = false;
    size_t block_start = 0;
    size_t blocks = 0;
    for (size_t i = 0; i < copy.size(); ++i) {
        const std::string & line = copy[i];
        if (starts_with(line, "// PRO-STRATA BEGIN")) {
            if (in_block) {
                std::fprintf(stderr, "FAIL %s:%zu: PRO-STRATA BEGIN inside the block opened at line %zu\n", copy_path,
                             i + 1, block_start + 1);
                ++failures;
            }
            in_block = true;
            block_start = i;
            ++blocks;
            continue;
        }
        if (starts_with(line, "// PRO-STRATA END")) {
            if (!in_block) {
                std::fprintf(stderr, "FAIL %s:%zu: PRO-STRATA END without a BEGIN\n", copy_path, i + 1);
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
            }
        } else {
            restored.push_back(line);
        }
    }
    if (in_block) {
        std::fprintf(stderr, "FAIL %s:%zu: PRO-STRATA BEGIN never ended\n", copy_path, block_start + 1);
        ++failures;
    }
    if (blocks == 0) {
        std::fprintf(stderr, "FAIL %s: no PRO-STRATA block (is this the copy?)\n", copy_path);
        ++failures;
    }

    // the copy, restored, is the submodule's file, byte for byte but for CRLF line ends (lf_only)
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
        std::fprintf(stderr, "FAIL: %s with its marked blocks restored differs from %s at upstream line %zu\n",
                     copy_path, upstream_path, first_diff + 1);
        if (first_diff < n) {
            std::fprintf(stderr, "  copy:     %s\n  upstream: %s\n", restored[first_diff].c_str(),
                         upstream[first_diff].c_str());
        } else {
            std::fprintf(stderr, "  copy has %zu lines restored, upstream %zu\n", restored.size(), upstream.size());
        }
        ++failures;
    }
    if (failures == 0) {
        std::printf("upstream_copy_test: %s OK (%zu marked blocks, %zu upstream lines match)\n", copy_path, blocks,
                    upstream.size());
    }
    return failures;
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc % 2 != 1) {
        std::fprintf(stderr, "usage: %s <copy> <submodule file> [<copy> <submodule file>]...\n", argv[0]);
        return 2;
    }
    int failures = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        failures += check(argv[i], argv[i + 1]);
    }
    if (failures) {
        std::fprintf(stderr, "upstream_copy_test: %d failure(s)\n", failures);
        return 1;
    }
    return 0;
}
