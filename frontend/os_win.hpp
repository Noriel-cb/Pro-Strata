// Pro-Strata: the front end's Win32 calls (Windows x64, MSVC). Nothing here is compiled on Linux.
//
// A program this front end starts (the engine, strata-pack, strata-mtp, strata-poly --plan) is started with
// CreateProcessW, suspended, put in one Job Object that kills every process in it when its last handle closes
// (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE), then resumed. The job's handle is never closed and is not inheritable, so the
// system closes it when this process ends, however it ends, and that ends the children: the Windows counterpart of
// Linux's PR_SET_PDEATHSIG (engine.hpp). A child inherits only its three standard handles (a handle list), so it never
// holds another child's pipe end. Paths are UTF-8 here and UTF-16 at each Win32 call. The pure rules (names, quoting,
// the environment, the cache folder) are in os_rules.hpp, where `make test` checks them on Linux as well.
#pragma once

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>

#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "os_rules.hpp"

namespace strata_frontend {
namespace win {

inline std::wstring widen(const std::string & s) {
    if (s.empty()) {
        return std::wstring();
    }
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) {
        return std::wstring();
    }
    std::wstring w((size_t) n, L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}

inline std::string narrow(const std::wstring & w) {
    if (w.empty()) {
        return std::string();
    }
    const int n = ::WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    if (n <= 0) {
        return std::string();
    }
    std::string s((size_t) n, '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

// The system's words for a Win32 error, without the line end, and its number.
inline std::string error_text(DWORD code) {
    wchar_t * msg = nullptr;
    const DWORD n = ::FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                     nullptr, code, 0, reinterpret_cast<wchar_t *>(&msg), 0, nullptr);
    std::string text = n > 0 && msg != nullptr ? narrow(std::wstring(msg, n)) : std::string();
    if (msg != nullptr) {
        ::LocalFree(msg);
    }
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '.')) {
        text.pop_back();
    }
    return (text.empty() ? std::string("error") : text) + " (" + std::to_string((unsigned long) code) + ")";
}

// This process's arguments in UTF-8 (main's argv is in the ANSI code page), as llama.cpp's common/arg.cpp reads them.
inline std::vector<std::string> utf8_argv() {
    std::vector<std::string> out;
    int n = 0;
    wchar_t ** w = ::CommandLineToArgvW(::GetCommandLineW(), &n);
    if (w == nullptr) {
        return out;
    }
    for (int i = 0; i < n; ++i) {
        out.push_back(narrow(w[i]));
    }
    ::LocalFree(w);
    return out;
}

// An environment variable in UTF-8; false when it is not set (an empty value is set).
inline bool getenv_utf8(const char * name, std::string & value) {
    const std::wstring wname = widen(name);
    std::vector<wchar_t> buf(256);
    while (true) {
        ::SetLastError(ERROR_SUCCESS);
        const DWORD n = ::GetEnvironmentVariableW(wname.c_str(), buf.data(), (DWORD) buf.size());
        if (n == 0) {
            if (::GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
                return false;
            }
            value.clear();
            return true;
        }
        if (n < buf.size()) {
            value = narrow(std::wstring(buf.data(), n));
            return true;
        }
        buf.resize(n);   // n is the size needed, its terminator included
    }
}

// The folder this program is in (Linux: /proc/self/exe).
inline std::string self_dir() {
    std::vector<wchar_t> buf(MAX_PATH);
    while (buf.size() <= 32768) {
        const DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), (DWORD) buf.size());
        if (n == 0) {
            return ".";
        }
        if (n < buf.size()) {
            return dir_name(narrow(std::wstring(buf.data(), n)), true);
        }
        buf.resize(buf.size() * 2);
    }
    return ".";
}

// A file that can be started: it exists and is not a folder (Linux: access X_OK).
inline bool file_runnable(const std::string & p) {
    const DWORD a = ::GetFileAttributesW(widen(p).c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

// A file's size and last write time in ns since 1970 (Linux: stat's st_size and st_mtim). As stat does, a symbolic
// link is followed: CreateFileW without FILE_FLAG_OPEN_REPARSE_POINT opens the link's target, where
// GetFileAttributesExW would describe the link itself (size 0, the link's own time). A folder cannot be opened without
// FILE_FLAG_BACKUP_SEMANTICS, so a folder gives false, as before.
inline bool file_stamp(const std::string & p, uint64_t & size, int64_t & mtime_ns) {
    const HANDLE h = ::CreateFileW(widen(p).c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    BY_HANDLE_FILE_INFORMATION d{};
    const bool ok = ::GetFileInformationByHandle(h, &d) && (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0;
    ::CloseHandle(h);
    if (!ok) {
        return false;
    }
    size = ((uint64_t) d.nFileSizeHigh << 32) | d.nFileSizeLow;
    const uint64_t ft = ((uint64_t) d.ftLastWriteTime.dwHighDateTime << 32) | d.ftLastWriteTime.dwLowDateTime;
    mtime_ns = ((int64_t) ft - 116444736000000000LL) * 100;   // 100 ns steps since 1601 -> ns since 1970
    return true;
}

// Every folder of `path` (Linux: mkdir per component, 0755). The folders take the user profile's access list.
inline bool make_dirs(const std::string & path) {
    std::error_code ec;
    std::filesystem::create_directories(u8_path(path), ec);
    return !ec && std::filesystem::is_directory(u8_path(path), ec);
}

// The names in a folder; false when it cannot be read (Linux: opendir).
inline bool list_names(const std::string & dir, std::vector<std::string> & names) {
    std::error_code ec;
    std::filesystem::directory_iterator it(u8_path(dir), ec);
    if (ec) {
        return false;
    }
    for (const std::filesystem::directory_iterator end{}; it != end; it.increment(ec)) {
        if (ec) {
            break;
        }
        const std::u8string n = it->path().filename().u8string();
        names.emplace_back(n.begin(), n.end());
    }
    return true;
}

// The RAM a start can count on (Linux: /proc/meminfo and cgroup v2), as the engines read it.
inline uint64_t mem_available() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    return ::GlobalMemoryStatusEx(&m) ? (uint64_t) m.ullAvailPhys : 0;
}

// ---- children ---------------------------------------------------------------------------------------------------------

// The one job every child is put in. Made once; its handle is kept until this process ends.
struct KillJob {
    HANDLE handle = nullptr;
    std::string error;
};

inline const KillJob & kill_on_close_job() {
    static const KillJob job = [] {
        KillJob j;
        j.handle = ::CreateJobObjectW(nullptr, nullptr);   // no security attributes: not inheritable
        if (j.handle == nullptr) {
            j.error = "CreateJobObjectW: " + error_text(::GetLastError());
            return j;
        }
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!::SetInformationJobObject(j.handle, JobObjectExtendedLimitInformation, &li, sizeof li)) {
            j.error = "SetInformationJobObject: " + error_text(::GetLastError());
            ::CloseHandle(j.handle);
            j.handle = nullptr;
        }
        return j;
    }();
    return job;
}

// An inheritable copy of one of this process's standard handles, or of NUL when it has none (a program started
// without a console). The caller closes it once the child is started.
inline HANDLE inheritable_std(DWORD which, bool write) {
    const HANDLE h = ::GetStdHandle(which);
    HANDLE dup = nullptr;
    if (h != nullptr && h != INVALID_HANDLE_VALUE &&
        ::DuplicateHandle(::GetCurrentProcess(), h, ::GetCurrentProcess(), &dup, 0, TRUE, DUPLICATE_SAME_ACCESS)) {
        return dup;
    }
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    const HANDLE nul = ::CreateFileW(L"NUL", write ? GENERIC_WRITE : GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    return nul == INVALID_HANDLE_VALUE ? nullptr : nul;
}

inline void close_handle(HANDLE & h) {
    if (h != nullptr && h != INVALID_HANDLE_VALUE) {
        ::CloseHandle(h);
    }
    h = nullptr;
}

struct Child {
    HANDLE process = nullptr;
    DWORD  pid     = 0;
};

// Starts `exe` with `args` (args[0] is its argv[0]) and the three given handles, which must be inheritable; they are
// the only handles it inherits. `env`: added to this process's environment where not already set (os_rules.hpp,
// env_merge); empty: this process's environment as it is. `new_group`: the child is the root of a new process group,
// so Ctrl+C in the console reaches this process only, which then sends the engine QUIT. The child is in the kill job
// before it runs a single instruction; if it cannot be put there it is ended and the start fails.
inline bool spawn(const std::string & exe, const std::vector<std::string> & args,
                  const std::vector<std::pair<std::string, std::string>> & env, HANDLE in, HANDLE out, HANDLE err_h,
                  bool new_group, Child & child, std::string & err) {
    const KillJob & job = kill_on_close_job();
    if (job.handle == nullptr) {
        err = job.error;
        return false;
    }
    const std::wstring wexe = widen(exe);
    std::wstring cmd = widen(win_command_line(args));
    if (cmd.size() >= 32767) {
        err = "the command line for " + exe + " is " + std::to_string(cmd.size()) +
              " characters, more than Windows takes (32,766)";
        return false;
    }

    std::wstring block;   // the environment: entries, each ending in L'\0', then one more L'\0'
    if (!env.empty()) {
        std::vector<std::wstring> entries;
        wchar_t * parent = ::GetEnvironmentStringsW();
        if (parent != nullptr) {
            for (const wchar_t * p = parent; *p != L'\0';) {
                const std::wstring e(p);
                entries.push_back(e);
                p += e.size() + 1;
            }
            ::FreeEnvironmentStringsW(parent);
        }
        std::vector<std::pair<std::wstring, std::wstring>> wpairs;
        for (const auto & [k, v] : env) {
            wpairs.emplace_back(widen(k), widen(v));
        }
        for (const std::wstring & e : env_merge(entries, wpairs)) {
            block += e;
            block.push_back(L'\0');
        }
        block.push_back(L'\0');
    }

    // the handle list: each handle once (stdout and stderr may be one handle)
    std::vector<HANDLE> handles;
    for (HANDLE h : {in, out, err_h}) {
        if (h != nullptr && h != INVALID_HANDLE_VALUE && std::find(handles.begin(), handles.end(), h) == handles.end()) {
            handles.push_back(h);
        }
    }
    SIZE_T attr_size = 0;
    ::InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
    std::vector<unsigned char> attr_buf(attr_size);
    auto * attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
    if (!::InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size)) {
        err = "InitializeProcThreadAttributeList: " + error_text(::GetLastError());
        return false;
    }
    if (!handles.empty() &&
        !::UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles.data(),
                                     handles.size() * sizeof(HANDLE), nullptr, nullptr)) {
        err = "UpdateProcThreadAttribute: " + error_text(::GetLastError());
        ::DeleteProcThreadAttributeList(attrs);
        return false;
    }

    STARTUPINFOEXW si{};
    si.StartupInfo.cb         = sizeof si;
    si.StartupInfo.dwFlags    = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput  = in;
    si.StartupInfo.hStdOutput = out;
    si.StartupInfo.hStdError  = err_h;
    si.lpAttributeList        = attrs;
    const DWORD flags = CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT |
                        (new_group ? CREATE_NEW_PROCESS_GROUP : 0);
    PROCESS_INFORMATION pi{};
    const BOOL ok = ::CreateProcessW(wexe.c_str(), cmd.data(), nullptr, nullptr, !handles.empty(), flags,
                                     block.empty() ? nullptr : block.data(), nullptr, &si.StartupInfo, &pi);
    const DWORD create_error = ok ? 0 : ::GetLastError();
    ::DeleteProcThreadAttributeList(attrs);
    if (!ok) {
        err = "CreateProcessW " + exe + ": " + error_text(create_error);
        return false;
    }
    if (!::AssignProcessToJobObject(job.handle, pi.hProcess)) {
        err = "AssignProcessToJobObject: " + error_text(::GetLastError()) + "; " + exe + " was not started";
        ::TerminateProcess(pi.hProcess, 1);
        ::WaitForSingleObject(pi.hProcess, INFINITE);
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
        return false;
    }
    if (::ResumeThread(pi.hThread) == (DWORD) -1) {
        err = "ResumeThread: " + error_text(::GetLastError()) + "; " + exe + " was not started";
        ::TerminateProcess(pi.hProcess, 1);
        ::WaitForSingleObject(pi.hProcess, INFINITE);
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
        return false;
    }
    ::CloseHandle(pi.hThread);
    child.process = pi.hProcess;
    child.pid     = pi.dwProcessId;
    return true;
}

// Waits for a child to end and closes its handle; its exit code.
inline DWORD wait_exit(HANDLE & process) {
    ::WaitForSingleObject(process, INFINITE);
    DWORD code = (DWORD) -1;
    if (!::GetExitCodeProcess(process, &code)) {
        code = (DWORD) -1;
    }
    close_handle(process);
    return code;
}

// Starts a program with this process's three standard handles, waits for its end; false (and `err`) when it could not
// be started. `merge_stdout`: its stdout is this process's stderr, as run_to_end wants.
inline bool run_and_wait(const std::string & exe, const std::vector<std::string> & args, bool merge_stdout, DWORD & code,
                         std::string & err) {
    HANDLE in  = inheritable_std(STD_INPUT_HANDLE, false);
    HANDLE out = inheritable_std(merge_stdout ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE, true);
    HANDLE eh  = inheritable_std(STD_ERROR_HANDLE, true);
    Child c;
    const bool started = spawn(exe, args, {}, in, out, eh, /* new_group */ false, c, err);
    close_handle(in);
    close_handle(out);
    close_handle(eh);
    if (!started) {
        return false;
    }
    code = wait_exit(c.process);
    return true;
}

// main.cpp's run_to_end: the program's output on this process's stderr; its exit code, -1 when it was not started or
// ended with a crash status (0xC0000000 and up; Linux: killed by a signal).
inline int run_to_end(const std::string & exe, const std::vector<std::string> & args) {
    std::vector<std::string> argv = {exe};
    argv.insert(argv.end(), args.begin(), args.end());
    DWORD code = 0;
    std::string err;
    if (!run_and_wait(exe, argv, /* merge_stdout */ true, code, err)) {
        std::fprintf(stderr, "unbiased-strata: %s\n", err.c_str());
        return -1;
    }
    return code >= 0xC0000000u ? -1 : (int) code;
}

// --plan's strata-poly: the three standard handles inherited, its exit code returned unchanged (Linux: execv).
inline bool run_inherit(const std::string & exe, const std::vector<std::string> & args, DWORD & code, std::string & err) {
    return run_and_wait(exe, args, /* merge_stdout */ false, code, err);
}

// ---- the pictures file --------------------------------------------------------------------------------------------------

// The temporary folder (GetTempPathW: TMP, TEMP, USERPROFILE or the Windows folder), with its separator at the end.
inline std::string temp_dir() {
    std::vector<wchar_t> buf(MAX_PATH + 1);
    while (true) {
        const DWORD n = ::GetTempPathW((DWORD) buf.size(), buf.data());
        if (n == 0) {
            return std::string();
        }
        if (n < buf.size()) {
            return narrow(std::wstring(buf.data(), n));
        }
        buf.resize(n + 1);
    }
}

// A new file only this process made: <temp>\unbiased-strata-pictures-<pid>-<16 hex digits>, created exclusively
// (Linux: mkstemp in /tmp). Its path in `path`; nullptr and `err` when none could be made.
inline std::FILE * temp_file(std::string & path, std::string & err) {
    const std::string dir = temp_dir();
    if (dir.empty()) {
        err = "cannot create the pictures file: no temporary folder (GetTempPathW: " + error_text(::GetLastError()) + ")";
        return nullptr;
    }
    std::random_device rd;
    for (int attempt = 0; attempt < 16; ++attempt) {
        const uint64_t r = ((uint64_t) rd() << 32) ^ (uint64_t) rd();
        char tail[64];
        std::snprintf(tail, sizeof tail, "unbiased-strata-pictures-%lu-%016llx", (unsigned long) ::GetCurrentProcessId(),
                      (unsigned long long) r);
        const std::string p = dir + tail;
        int fd = -1;
        const errno_t e = ::_wsopen_s(&fd, widen(p).c_str(), _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _SH_DENYWR,
                                      _S_IREAD | _S_IWRITE);
        if (e == EEXIST) {
            continue;
        }
        if (e != 0 || fd < 0) {
            break;
        }
        std::FILE * f = ::_fdopen(fd, "wb");
        if (f == nullptr) {
            ::_close(fd);
            ::_wremove(widen(p).c_str());
            err = "cannot open the pictures file";
            return nullptr;
        }
        path = p;
        return f;
    }
    err = "cannot create the pictures file";
    return nullptr;
}

// The 8.3 form of an existing path ("C:\Users\AB~1\..."), or "" when the volume keeps none.
inline std::string short_path(const std::string & p) {
    const std::wstring w = widen(p);
    const DWORD n = ::GetShortPathNameW(w.c_str(), nullptr, 0);
    if (n == 0) {
        return std::string();
    }
    std::wstring s((size_t) n, L'\0');
    const DWORD m = ::GetShortPathNameW(w.c_str(), s.data(), n);
    if (m == 0 || m >= n) {
        return std::string();
    }
    s.resize(m);
    return narrow(s);
}

}  // namespace win
}  // namespace strata_frontend

#endif  // _WIN32
