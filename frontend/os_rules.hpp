// Pro-Strata: the front end's rules that differ between Linux and Windows, written once and pure.
//
// Each rule takes `bool win` (default: the system this is compiled for), so `make test` checks the Windows rule on
// Linux too (frontend/tests/os_rules_test.cpp). Only the C++ library is used here; the Win32 calls are in os_win.hpp.
// On Linux every rule gives what the front end gave before this file: base_name, dir_name and the cache folder are the
// lines main.cpp and engine_route.hpp had, and the three file helpers are std::fopen, std::rename and std::remove.
// Inside the front end a path is UTF-8 on Windows; it becomes UTF-16 at each Win32 call.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <filesystem>
#include <system_error>
#endif

namespace strata_frontend {

#ifdef _WIN32
inline constexpr bool kWin = true;
#else
inline constexpr bool kWin = false;
#endif

// ---- names ----------------------------------------------------------------------------------------------------------

inline bool is_sep(char c, bool win = kWin) {
    return c == '/' || (win && c == '\\');
}

// "X:" at the start of a Windows path (a drive letter), which base_name and dir_name keep apart from the name
inline bool has_drive(const std::string & path, bool win = kWin) {
    return win && path.size() >= 2 && path[1] == ':' &&
           ((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z'));
}

inline size_t last_sep(const std::string & path, bool win = kWin) {
    if (!win) {
        return path.find_last_of('/');
    }
    return path.find_last_of("/\\");
}

inline std::string base_name(const std::string & path, bool win = kWin) {
    if (!win) {
        const size_t s = path.find_last_of('/');
        return s == std::string::npos ? path : path.substr(s + 1);
    }
    const size_t s = last_sep(path, true);
    if (s == std::string::npos) {
        return has_drive(path, true) ? path.substr(2) : path;
    }
    return path.substr(s + 1);
}

inline std::string dir_name(const std::string & path, bool win = kWin) {
    if (!win) {
        const size_t s = path.find_last_of('/');
        return s == std::string::npos ? std::string(".") : (s == 0 ? std::string("/") : path.substr(0, s));
    }
    const size_t drive = has_drive(path, true) ? 2 : 0;
    const size_t s = last_sep(path, true);
    if (s == std::string::npos) {
        return drive ? path.substr(0, 2) : std::string(".");   // "C:x" is in "C:"
    }
    if (s == drive) {
        return path.substr(0, s + 1);                           // "C:\x" is in "C:\", "/x" in "/"
    }
    return path.substr(0, s);
}

inline std::string ascii_lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
    }
    return s;
}

inline bool ends_with_exe(const std::string & name) {
    return name.size() >= 4 && ascii_lower(name.substr(name.size() - 4)) == ".exe";
}

// The name a program is known by, to compare with "strata-poly": the base name; on Windows lower-cased (file names do
// not differ by case there) and without its ".exe".
inline std::string program_name(const std::string & path, bool win = kWin) {
    std::string b = base_name(path, win);
    if (!win) {
        return b;
    }
    b = ascii_lower(b);
    if (ends_with_exe(b)) {
        b.resize(b.size() - 4);
    }
    return b;
}

// The file a program named `name` is in: the name itself, or on Windows the name with ".exe" unless it has one.
inline std::string exe_file(const std::string & name, bool win = kWin) {
    return win && !ends_with_exe(name) ? name + ".exe" : name;
}

// A bare name (looked up beside the front end) has no folder in it.
inline bool is_bare_name(const std::string & p, bool win = kWin) {
    if (!win) {
        return p.find('/') == std::string::npos;
    }
    return p.find_first_of("/\\:") == std::string::npos;
}

// Linux: starts with '/'. Windows: a drive and a separator ("C:\", "C:/") or two separators ("\\server\share").
inline bool is_absolute(const std::string & p, bool win = kWin) {
    if (!win) {
        return !p.empty() && p[0] == '/';
    }
    return (has_drive(p, true) && p.size() >= 3 && is_sep(p[2], true)) ||
           (p.size() >= 2 && is_sep(p[0], true) && is_sep(p[1], true));
}

// ---- the cache folder (packs, MTP draft layers) ---------------------------------------------------------------------

// The user's cache root. Linux: $XDG_CACHE_HOME when absolute, else $HOME/.cache when HOME is absolute, else
// /tmp/.cache. Windows: %LOCALAPPDATA% when absolute, else %USERPROFILE%\AppData\Local when absolute, else "" (none:
// the caller says so). nullptr: the variable is not set.
inline std::string cache_root(const char * xdg, const char * home, const char * localappdata, const char * userprofile,
                              bool win = kWin) {
    if (!win) {
        return xdg != nullptr && xdg[0] == '/' ? std::string(xdg)
             : std::string(home != nullptr && home[0] == '/' ? home : "/tmp") + "/.cache";
    }
    if (localappdata != nullptr && is_absolute(localappdata, true)) {
        return localappdata;
    }
    if (userprofile != nullptr && is_absolute(userprofile, true)) {
        return std::string(userprofile) + "\\AppData\\Local";
    }
    return std::string();
}

// Where a model's pack (kind "packs") or draft layer ("mtp") is kept under `root`: the model's file name and a hash of
// its full path as given, so two copies do not share one.
inline std::string cache_dir(const std::string & root, const std::string & kind, const std::string & model,
                             bool win = kWin) {
    uint64_t h = 1469598103934665603ULL;   // FNV-1a
    for (unsigned char c : model) {
        h = (h ^ c) * 1099511628211ULL;
    }
    std::string stem = base_name(model, win);
    if (stem.size() > 5 && stem.compare(stem.size() - 5, 5, ".gguf") == 0) {
        stem.resize(stem.size() - 5);
    }
    const size_t of = stem.find("-00001-of-");
    if (of != std::string::npos) {
        stem.resize(of);
    }
    char hex[20];
    std::snprintf(hex, sizeof hex, "%08llx", (unsigned long long) (h & 0xffffffffULL));
    const char * sep = win ? "\\" : "/";
    return root + sep + "pro-strata" + sep + kind + sep + stem + "-" + hex;
}

// ---- starting a program on Windows: its command line and environment ------------------------------------------------

// One argument as the Microsoft C runtime and CommandLineToArgvW read it back: always quoted; a run of backslashes is
// doubled before a quote (2n, and 2n+1 with an escaped literal quote) and before the closing quote, kept as it is
// anywhere else.
inline std::string win_quote_arg(const std::string & arg) {
    std::string out = "\"";
    for (size_t i = 0;; ++i) {
        size_t backslashes = 0;
        while (i < arg.size() && arg[i] == '\\') {
            ++i;
            ++backslashes;
        }
        if (i == arg.size()) {
            out.append(backslashes * 2, '\\');
            break;
        }
        if (arg[i] == '"') {
            out.append(backslashes * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(backslashes, '\\');
            out.push_back(arg[i]);
        }
    }
    out.push_back('"');
    return out;
}

// The whole command line: argv[0] (the program's path, which cannot hold a quote on Windows) in plain quotes, since
// the runtime reads the program name without escapes, then every other argument by win_quote_arg.
inline std::string win_command_line(const std::vector<std::string> & args) {
    std::string line;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) {
            line.push_back(' ');
        }
        line += i == 0 ? "\"" + args[0] + "\"" : win_quote_arg(args[i]);
    }
    return line;
}

// An environment entry's name: up to the first '=' after the first character (Windows keeps "=C:=C:\dir" entries,
// whose names start with '=').
template <typename S> S env_name(const S & entry) {
    const size_t eq = entry.find((typename S::value_type) '=', 1);
    return eq == S::npos ? entry : entry.substr(0, eq);
}

template <typename S> S env_upper(S s) {
    for (auto & c : s) {
        if (c >= 'a' && c <= 'z') {
            c = (typename S::value_type) (c - 'a' + 'A');
        }
    }
    return s;
}

// The child's environment on Windows: the parent's entries ("NAME=value"), plus each of `pairs` whose name is not
// already there, names compared without regard to case as Windows does. What the operator set wins, as Linux's
// setenv(k, v, 0). A new entry goes in name order (the order Windows keeps the block in) after the leading "=X:"
// entries. Works on std::string (tests) and std::wstring (os_win.hpp).
template <typename S>
std::vector<S> env_merge(std::vector<S> entries, const std::vector<std::pair<S, S>> & pairs) {
    for (const auto & [k, v] : pairs) {
        const S key = env_upper(k);
        bool present = false;
        for (const S & e : entries) {
            if (env_upper(env_name(e)) == key) {
                present = true;
                break;
            }
        }
        if (present) {
            continue;
        }
        size_t at = 0;
        while (at < entries.size() && !entries[at].empty() && entries[at][0] == '=') {
            ++at;
        }
        while (at < entries.size() && env_upper(env_name(entries[at])) < key) {
            ++at;
        }
        S entry = k;
        entry.push_back((typename S::value_type) '=');
        entry += v;
        entries.insert(entries.begin() + (std::ptrdiff_t) at, entry);
    }
    return entries;
}

// The pictures file's path goes on the GENI line as one space-separated field, and the engines read a field with '='
// as a key: a path with a space, a tab, a line end or '=' cannot be handed over.
inline bool protocol_path_ok(const std::string & p) {
    return !p.empty() && p.find_first_of(" \t\r\n=") == std::string::npos;
}

// What a dead engine's exit code says. Linux's words for an ordinary code; Windows' crash statuses (0xC0000005 and
// the others from 0xC0000000 up) in hex.
inline std::string exit_words(uint32_t code) {
    if (code < 0xC0000000u) {
        return "engine exited with code " + std::to_string(code);
    }
    char hex[16];
    std::snprintf(hex, sizeof hex, "0x%08X", (unsigned) code);
    return std::string("engine ended with status ") + hex;
}

// ---- files: open, replace, remove ------------------------------------------------------------------------------------

#ifdef _WIN32
inline std::filesystem::path u8_path(const std::string & p) {
    return std::filesystem::path(std::u8string(p.begin(), p.end()));
}
#endif

// std::fopen on Linux; on Windows the UTF-8 path opened as UTF-16 (fopen would read it in the ANSI code page).
inline std::FILE * open_file(const std::string & path, const char * mode) {
#ifdef _WIN32
    const std::wstring wmode(mode, mode + std::char_traits<char>::length(mode));
    return ::_wfopen(u8_path(path).c_str(), wmode.c_str());
#else
    return std::fopen(path.c_str(), mode);
#endif
}

// Moves `from` over `to`. std::rename on Linux; on Windows std::rename fails when `to` exists, and
// std::filesystem::rename replaces it (the standard's rule).
inline bool replace_file(const std::string & from, const std::string & to) {
#ifdef _WIN32
    std::error_code ec;
    std::filesystem::rename(u8_path(from), u8_path(to), ec);
    return !ec;
#else
    return std::rename(from.c_str(), to.c_str()) == 0;
#endif
}

inline bool remove_file(const std::string & path) {
#ifdef _WIN32
    return ::_wremove(u8_path(path).c_str()) == 0;
#else
    return std::remove(path.c_str()) == 0;
#endif
}

}  // namespace strata_frontend
