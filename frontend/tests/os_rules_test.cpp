// Pro-Strata: frontend/os_rules.hpp, the rules that differ between Linux and Windows, both flavours checked on any
// system. No model, no GPU, no llama.cpp.
//
//   c++ -std=c++20 -I frontend frontend/tests/os_rules_test.cpp -o os_rules_test && ./os_rules_test
//
// Cases:
//   1. names: base_name, dir_name, program_name, exe_file, is_bare_name, is_absolute for Windows paths (drive letters,
//      `\`, spaces, ".exe" in any case, a server share) and the Linux flavour unchanged (`\` is part of a name there)
//   2. the cache folder: Linux's value pinned to the code before os_rules.hpp (packs and draft layers already made are
//      found), XDG_CACHE_HOME first, /tmp/.cache without HOME; Windows under %LOCALAPPDATA%\pro-strata, the
//      USERPROFILE fallback, none when neither is a full path
//   3. the command line: each argument through win_command_line and back through the Microsoft runtime's reading
//      (written below) comes out whole
//   4. the environment: a new name added in order, a name already set (in any case) kept with its value, an empty
//      value kept, the "=C:" entries first
//   5. a pictures path the GENI line can carry; what a dead engine's exit code says
#include "os_rules.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace strata_frontend;

static int failures = 0;
static int checks = 0;
#define CHECK(cond) do { ++checks; if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

// The Microsoft C runtime's (and CommandLineToArgvW's) reading of a command line, from its documented rules: the
// program name runs to the next quote when it starts with one, else to the first space or tab, with no escapes; after
// it, arguments are split on spaces and tabs outside quotes; 2n backslashes before a quote give n and the quote opens
// or closes quoting, 2n+1 give n and a literal quote; inside quotes a doubled quote is a literal quote; backslashes
// anywhere else are literal.
static std::vector<std::string> msvc_parse(const std::string & line) {
    std::vector<std::string> out;
    size_t i = 0;
    std::string arg;
    if (i < line.size() && line[i] == '"') {
        ++i;
        while (i < line.size() && line[i] != '"') {
            arg.push_back(line[i++]);
        }
        if (i < line.size()) {
            ++i;
        }
    } else {
        while (i < line.size() && line[i] != ' ' && line[i] != '\t') {
            arg.push_back(line[i++]);
        }
    }
    out.push_back(arg);
    while (true) {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) {
            ++i;
        }
        if (i >= line.size()) {
            break;
        }
        arg.clear();
        bool quoted = false;
        while (i < line.size()) {
            const char c = line[i];
            if (c == '\\') {
                size_t n = 0;
                while (i < line.size() && line[i] == '\\') {
                    ++n;
                    ++i;
                }
                if (i < line.size() && line[i] == '"') {
                    arg.append(n / 2, '\\');
                    if (n % 2 == 1) {
                        arg.push_back('"');
                        ++i;
                    }
                    // an even count leaves the quote to the next turn, where it opens or closes quoting
                } else {
                    arg.append(n, '\\');
                }
                continue;
            }
            if (c == '"') {
                if (quoted && i + 1 < line.size() && line[i + 1] == '"') {
                    arg.push_back('"');
                    i += 2;
                    continue;
                }
                quoted = !quoted;
                ++i;
                continue;
            }
            if (!quoted && (c == ' ' || c == '\t')) {
                break;
            }
            arg.push_back(c);
            ++i;
        }
        out.push_back(arg);
    }
    return out;
}

int main() {
    // 1. names
    {
        const std::string p = "C:\\Pro Strata\\bin\\strata-poly.exe";
        CHECK(base_name(p, true) == "strata-poly.exe");
        CHECK(dir_name(p, true) == "C:\\Pro Strata\\bin");
        CHECK(program_name(p, true) == "strata-poly");
        CHECK(program_name("C:/x/Strata-Poly.EXE", true) == "strata-poly");
        CHECK(base_name("C:/x/Strata-Poly.EXE", true) == "Strata-Poly.EXE");
        CHECK(dir_name("C:/x/Strata-Poly.EXE", true) == "C:/x");
        CHECK(program_name("\\\\server\\share\\strata.exe", true) == "strata");
        CHECK(dir_name("\\\\server\\share\\strata.exe", true) == "\\\\server\\share");
        CHECK(program_name("strata-poly", true) == "strata-poly");
        CHECK(dir_name("strata-poly", true) == ".");
        CHECK(dir_name("C:\\x.exe", true) == "C:\\");
        CHECK(dir_name("C:x", true) == "C:");
        CHECK(base_name("C:x", true) == "x");
        CHECK(dir_name("\\x", true) == "\\");
        CHECK(exe_file("strata", true) == "strata.exe");
        CHECK(exe_file("strata.EXE", true) == "strata.EXE");
        CHECK(exe_file("C:\\e run\\strata-pack", true) == "C:\\e run\\strata-pack.exe");
        CHECK(is_bare_name("strata-poly", true) && is_bare_name("strata-poly.exe", true));
        CHECK(!is_bare_name("bin\\strata-poly", true) && !is_bare_name("bin/strata-poly", true) &&
              !is_bare_name("C:strata-poly", true));
        CHECK(is_absolute("C:\\Users\\A B\\AppData\\Local", true) && is_absolute("C:/x", true) &&
              is_absolute("\\\\server\\share", true));
        CHECK(!is_absolute("C:x", true) && !is_absolute("x\\y", true) && !is_absolute("", true) &&
              !is_absolute("\\x", true));
        // the Linux flavour: what the front end had before
        CHECK(base_name("/e/run/strata-poly", false) == "strata-poly");
        CHECK(dir_name("/e/run/strata-poly", false) == "/e/run");
        CHECK(dir_name("/strata", false) == "/");
        CHECK(dir_name("strata", false) == ".");
        CHECK(program_name("/e/run/strata-poly", false) == "strata-poly");
        CHECK(program_name("/e/run/strata-poly.exe", false) == "strata-poly.exe");   // a name like any other
        CHECK(program_name("/e/run/Strata-Poly", false) == "Strata-Poly");
        CHECK(base_name("a\\b", false) == "a\\b" && dir_name("a\\b", false) == ".");   // one name on Linux
        CHECK(exe_file("strata", false) == "strata");
        CHECK(is_bare_name("a\\b", false) && is_bare_name("C:x", false) && !is_bare_name("bin/strata", false));
        CHECK(is_absolute("/x", false) && !is_absolute("C:\\x", false) && !is_absolute("", false));
        CHECK(!is_sep('\\', false) && is_sep('\\', true) && is_sep('/', false) && is_sep('/', true));
    }
    // 2. the cache folder
    {
        // pinned: what main.cpp's cache_dir_for gave before os_rules.hpp, for the models route_test names
        const std::string pack = "/m/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf";
        const std::string mtp  = "/m/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf";
        CHECK(cache_root(nullptr, "/home/u", nullptr, nullptr, false) == "/home/u/.cache");
        CHECK(cache_dir(cache_root(nullptr, "/home/u", nullptr, nullptr, false), "packs", pack, false) ==
              "/home/u/.cache/pro-strata/packs/Qwen3.8-Flash-Next-UD-IQ3_XXS-54b9cc75");
        CHECK(cache_dir(cache_root(nullptr, "/home/u", nullptr, nullptr, false), "mtp", mtp, false) ==
              "/home/u/.cache/pro-strata/mtp/mtp-Qwen3.8-Flash-Next-Q4_K_M-d6a53d2c");
        CHECK(cache_root("/x", "/home/u", nullptr, nullptr, false) == "/x");             // XDG_CACHE_HOME first
        CHECK(cache_root("rel", "/home/u", nullptr, nullptr, false) == "/home/u/.cache"); // when it is a full path
        CHECK(cache_root(nullptr, nullptr, nullptr, nullptr, false) == "/tmp/.cache");
        CHECK(cache_root(nullptr, "rel", nullptr, nullptr, false) == "/tmp/.cache");
        CHECK(cache_root(nullptr, "/home/u", "C:\\L", "C:\\U", false) == "/home/u/.cache");   // Windows' are not read
        // Windows
        const std::string wmodel = "C:\\Models\\Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf";
        const std::string lad = "C:\\Users\\A B\\AppData\\Local";
        CHECK(cache_root(nullptr, nullptr, lad.c_str(), "C:\\Users\\A B", true) == lad);
        CHECK(cache_root(nullptr, nullptr, "D:\\Cache", "C:\\Users\\A B", true) == "D:\\Cache");   // LOCALAPPDATA first
        CHECK(cache_dir(cache_root(nullptr, nullptr, lad.c_str(), nullptr, true), "packs", wmodel, true) ==
              "C:\\Users\\A B\\AppData\\Local\\pro-strata\\packs\\Qwen3.8-Flash-Next-UD-IQ3_XXS-73ebbbfd");
        CHECK(cache_dir(lad, "mtp", "D:/m/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", true).rfind(
                  "C:\\Users\\A B\\AppData\\Local\\pro-strata\\mtp\\mtp-Qwen3.8-Flash-Next-Q4_K_M-", 0) == 0);
        CHECK(cache_root(nullptr, nullptr, nullptr, "C:\\Users\\A B", true) == "C:\\Users\\A B\\AppData\\Local");
        CHECK(cache_root(nullptr, nullptr, "rel", "C:\\Users\\A B", true) == "C:\\Users\\A B\\AppData\\Local");
        CHECK(cache_root(nullptr, nullptr, nullptr, nullptr, true).empty());
        CHECK(cache_root(nullptr, nullptr, "", "x", true).empty());
        CHECK(cache_root("/x", "/home/u", nullptr, nullptr, true).empty());                  // Linux's are not read
    }
    // 3. the command line
    {
        const std::vector<std::vector<std::string>> lines = {
            {"C:\\Pro Strata\\bin\\strata-poly.exe", "--serve", "--model", "C:\\My Models\\x.gguf"},
            {"C:\\e\\strata.exe", "C:\\dir\\", "C:\\dir with space\\", "a\"b", "a\\\"b", "a\\\\", "", "--kv", "q8_0"},
            {"C:\\e\\strata.exe", "tab\there", "\"", "\\", "\\\\\"", "x y z", "=", "a=b c", "trailing\\\\\\"},
            {"C:\\e\\strata.exe"},
        };
        for (const auto & args : lines) {
            const std::string line = win_command_line(args);
            CHECK(msvc_parse(line) == args);
        }
        CHECK(win_quote_arg("C:\\dir with space\\") == "\"C:\\dir with space\\\\\"");
        CHECK(win_quote_arg("") == "\"\"");
        CHECK(win_quote_arg("a\"b") == "\"a\\\"b\"");
        CHECK(win_command_line({"C:\\e run\\x.exe", "y"}) == "\"C:\\e run\\x.exe\" \"y\"");
    }
    // 4. the environment
    {
        using E = std::vector<std::string>;
        using P = std::vector<std::pair<std::string, std::string>>;
        const E parent = {"=C:=C:\\Pro Strata", "=D:=D:\\", "ALLUSERSPROFILE=C:\\ProgramData", "Path=C:\\Windows",
                          "STRATA_ROUTE_TAIL_SKIP=", "strata_route_prior=3", "windir=C:\\Windows"};
        const E got = env_merge(parent, P{{"STRATA_ROUTE_PRIOR", "1.5"}, {"STRATA_ROUTE_TAIL_SKIP", "4"},
                                          {"STRATA_PREFILL_STREAM_MIN", "16384"}, {"AAA", "1"}, {"ZZZ", "2"}});
        const E want = {"=C:=C:\\Pro Strata", "=D:=D:\\", "AAA=1", "ALLUSERSPROFILE=C:\\ProgramData", "Path=C:\\Windows",
                        "STRATA_PREFILL_STREAM_MIN=16384", "STRATA_ROUTE_TAIL_SKIP=", "strata_route_prior=3",
                        "windir=C:\\Windows", "ZZZ=2"};
        CHECK(got == want);
        CHECK(env_merge(E{}, P{{"A", "1"}}) == E{"A=1"});
        CHECK(env_merge(parent, P{}) == parent);
        // the first of two pairs with one name wins, as setenv(k, v, 0) twice does
        CHECK(env_merge(E{}, P{{"A", "1"}, {"a", "2"}}) == E{"A=1"});
        const std::vector<std::wstring> wgot = env_merge(std::vector<std::wstring>{L"=C:=C:\\", L"B=1"},
                                                         std::vector<std::pair<std::wstring, std::wstring>>{{L"A", L"2"}, {L"b", L"3"}});
        CHECK((wgot == std::vector<std::wstring>{L"=C:=C:\\", L"A=2", L"B=1"}));
    }
    // 5. the pictures path, the exit words
    {
        CHECK(protocol_path_ok("C:\\Users\\AB~1\\AppData\\Local\\Temp\\unbiased-strata-pictures-12-ab"));
        CHECK(protocol_path_ok("/tmp/unbiased-strata-pictures-Ab12Cd"));
        CHECK(!protocol_path_ok("C:\\Users\\A B\\AppData\\Local\\Temp\\unbiased-strata-pictures-12-ab"));
        CHECK(!protocol_path_ok("C:\\Temp\\a\tb"));
        CHECK(!protocol_path_ok("C:\\Te=mp\\x"));
        CHECK(!protocol_path_ok(""));
        CHECK(exit_words(3) == "engine exited with code 3");
        CHECK(exit_words(0) == "engine exited with code 0");
        CHECK(exit_words(0xC0000005u) == "engine ended with status 0xC0000005");
        CHECK(exit_words(0xBFFFFFFFu) == "engine exited with code 3221225471");
    }
    std::printf("os_rules_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
