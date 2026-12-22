// UnbiasedStrata: the front end's program. Mirrors llama.cpp's tools/server/server.cpp without router mode, MCP,
// server-side tools, the web UI and model downloads.
//
//   unbiased-strata --engine build/bin/strata-poly -m model.gguf [llama-server options] -- <engine options>
//
// Options before `--` are llama-server's (common_params_parse): -m/--model gives the GGUF the vocabulary and chat
// template are read from, --host/--port/--api-key/--threads-http the listener, --temp/--top-k/... the sampling
// defaults, --reasoning-format/--chat-template-kwargs/--jinja the chat handling. Options after `--` go to the engine
// as they are; `--serve` is added. The engine's READY line gives the context size.

#include "engine_route.hpp"
#include "strata_context.hpp"

#include "arg.h"
#include "common.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"
#include "server-common.h"
#include "server-stream.h"

#include <algorithm>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <clocale>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include "os_win.hpp"
#else
#include <dirent.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::function<void(int)> shutdown_handler;
std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        std::fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        std::exit(1);
    }
    if (shutdown_handler) {
        shutdown_handler(signal);
    }
}

#ifdef _WIN32
// Ctrl+C and Ctrl+Break in the console: the same shutdown as SIGINT on Linux (llama-server does the same). The engine
// is the root of its own process group, so Ctrl+C reaches only this process, which sends it QUIT.
BOOL WINAPI console_ctrl_handler(DWORD type) {
    if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) {
        signal_handler(SIGINT);
        return TRUE;
    }
    return FALSE;
}
#endif

void usage() {
    std::fprintf(stderr,
        "usage: unbiased-strata --engine <strata|strata-poly|path> -m <model.gguf> [llama-server options] -- <engine options>\n"
        "\n"
        "  --engine PATH          the engine binary; a bare name is looked up beside this program\n"
        "  -m, --model FILE       the GGUF the vocabulary and chat template are read from (no tensors are loaded)\n"
        "  --host, --port, --api-key, --threads-http, --temp, --top-k, --top-p, --min-p, --reasoning-format,\n"
        "  --chat-template-kwargs, --alias ...   llama-server options (see llama-server --help)\n"
        "  --mmproj FILE          the model's vision projector: image_url parts are encoded in this process and\n"
        "                         handed to the engine (Qwen family, Gemma 4); on the CPU (--threads N) unless\n"
        "                         --mmproj-gpu\n"
        "  --mmproj-gpu           encode on the card: about 1 GB of VRAM plus work buffers, taken before the engine\n"
        "                         sizes its expert cache only if the encoder loads first; for cards with room\n"
        "  --picture-cache N      keep the encoded rows of the last N pictures (default 64, up to 1 GiB) so a chat\n"
        "                         that resends its pictures every turn encodes each once; 0 turns it off\n"
        "  --plan                 print what the engine would take for this model and exit, from the model's\n"
        "                         header alone (nothing is made, loaded or started, no device asked): for a\n"
        "                         model `strata` runs, this program's answer; for any other, strata-poly's\n"
        "                         own --plan on the options after `--`. Needs --engine strata-poly\n"
        "  --                     everything after it is passed to the engine; --serve is added\n"
        "  -- --kv FMT            for a model `strata` runs (qwen4exp): fp16, q8_0 (strata's int8), q4_0 or k8v4;\n"
        "                         int8 when none is given. strata-poly's own are in its --help\n"
        "  kv formats for strata: fp16 q8_0 q4_0 k8v4\n"
        "  -- --tail-skip N, --cache-bias F, --vram-reserve-mib N   strata-poly's, passed on to `strata` for its\n"
        "                         models as STRATA_ROUTE_TAIL_SKIP, STRATA_ROUTE_PRIOR and its own --vram-reserve-mib\n"
        "  -- --resident-budget-gib N   for a model `strata` runs whose experts are read from the disk: up to N GiB\n"
        "                         of the most used kept in RAM, in place of 2; 0 asks for none (the file cache's reads)\n"
        "  -- --batch N           concurrent parallel sessions (same model, up to 8 per GPU; alias --slots N; also -np N)\n"
        "  -- --batch-mtp         with --batch N on `strata` + MTP: verify 1 MTP draft token per active batch slot\n"
        "  tuning for strata: --tail-skip --cache-bias --vram-reserve-mib --resident-budget-gib --batch --batch-mtp\n"
        "  a request's reasoning_budget_tokens (and reasoning_budget_message) caps its thinking, for either engine: when\n"
        "                         the count runs out the engine is stopped and the reply goes on after the message and\n"
        "                         the end tag, as llama-server's own cap does\n"
        "  thinking cap: reasoning_budget_tokens\n"
        "\n"
        "example (Qwen3.6-35B-A3B from its GGUF):\n"
        "  unbiased-strata --engine strata-poly -m Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --port 8080 \\\n"
        "      -- --model Qwen3.6-35B-A3B-UD-Q3_K_M.gguf --max-context 32768\n");
}

std::string self_dir() {
#ifdef _WIN32
    return strata_frontend::win::self_dir();
#else
    char buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) {
        return ".";
    }
    buf[n] = 0;
    std::string p(buf);
    const size_t slash = p.find_last_of('/');
    return slash == std::string::npos ? "." : p.substr(0, slash);
#endif
}

bool file_exists(const std::string & p) {
#ifdef _WIN32
    return strata_frontend::win::file_runnable(p);
#else
    return ::access(p.c_str(), X_OK) == 0;
#endif
}

// ---- one engine for every model (engine_route.hpp) -----------------------------------------------------------------

// The model's general.architecture and how many files it is split into, from its header (no tensor is read).
bool read_model_head(const std::string & path, std::string & arch, uint32_t & splits, std::string & err) {
    gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (g == nullptr) {
        err = "cannot read the GGUF header of " + path;
        return false;
    }
    arch.clear();
    splits = 1;
    const int64_t a = gguf_find_key(g, "general.architecture");
    if (a >= 0 && gguf_get_kv_type(g, a) == GGUF_TYPE_STRING) {
        arch = gguf_get_val_str(g, a);
    }
    const int64_t s = gguf_find_key(g, "split.count");
    if (s >= 0 && gguf_get_kv_type(g, s) == GGUF_TYPE_UINT16) {
        splits = std::max<uint32_t>(1, gguf_get_val_u16(g, s));
    }
    gguf_free(g);
    return true;
}

// A split model's files, from its first one's name ("<stem>-00001-of-0000N.gguf"); one file otherwise.
bool model_shards(const std::string & first, uint32_t splits, std::vector<std::string> & out, std::string & err) {
    out.clear();
    if (splits <= 1) {
        out.push_back(first);
        return true;
    }
    char tail[40];
    std::snprintf(tail, sizeof tail, "-00001-of-%05u.gguf", splits);
    if (first.size() <= std::strlen(tail) || first.compare(first.size() - std::strlen(tail), std::string::npos, tail) != 0) {
        err = first + " is split into " + std::to_string(splits) + " files but is not named as their first (" + tail + ")";
        return false;
    }
    const std::string stem = first.substr(0, first.size() - std::strlen(tail));
    for (uint32_t i = 1; i <= splits; ++i) {
        char part[40];
        std::snprintf(part, sizeof part, "-%05u-of-%05u.gguf", i, splits);
        out.push_back(stem + part);
    }
    return true;
}

bool stamp_shards(const std::vector<std::string> & files, std::vector<strata_frontend::ShardStamp> & out, std::string & err) {
    out.clear();
    for (const std::string & f : files) {
#ifdef _WIN32
        strata_frontend::ShardStamp s;
        if (!strata_frontend::win::file_stamp(f, s.size, s.mtime_ns)) {
            err = "the model's file " + f + " is missing";
            return false;
        }
        s.name = strata_frontend::base_name(f);
        out.push_back(s);
#else
        struct stat st {};
        if (::stat(f.c_str(), &st) != 0) {
            err = "the model's file " + f + " is missing";
            return false;
        }
        strata_frontend::ShardStamp s;
        s.name = strata_frontend::base_name(f);
        s.size = (uint64_t) st.st_size;
        s.mtime_ns = (int64_t) st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
        out.push_back(s);
#endif
    }
    return true;
}

bool make_dirs(const std::string & path) {
#ifdef _WIN32
    return strata_frontend::win::make_dirs(path);
#else
    for (size_t i = 1; i <= path.size(); ++i) {
        if (i == path.size() || path[i] == '/') {
            const std::string p = path.substr(0, i);
            if (::mkdir(p.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
    }
    return true;
#endif
}

// Where a model's pack is kept: the user's cache folder, never beside the model (a models folder may be read-only, or
// a project's). The name carries the model's file name and a hash of its full path, so two copies do not share one.
// Linux: ~/.cache/pro-strata (XDG_CACHE_HOME first); Windows: %LOCALAPPDATA%\pro-strata. The rule is os_rules.hpp's;
// "" on Windows when neither LOCALAPPDATA nor USERPROFILE gives a folder.
std::string cache_dir_for(const std::string & kind, const std::string & model) {
#ifdef _WIN32
    std::string lad, up;
    const bool has_lad = strata_frontend::win::getenv_utf8("LOCALAPPDATA", lad);
    const bool has_up  = strata_frontend::win::getenv_utf8("USERPROFILE", up);
    const std::string root = strata_frontend::cache_root(nullptr, nullptr, has_lad ? lad.c_str() : nullptr,
                                                         has_up ? up.c_str() : nullptr);
    if (root.empty()) {
        return std::string();
    }
#else
    const std::string root = strata_frontend::cache_root(std::getenv("XDG_CACHE_HOME"), std::getenv("HOME"), nullptr, nullptr);
#endif
    return strata_frontend::cache_dir(root, kind, model);
}
#ifdef _WIN32
const char * const kNoCacheFolder =
    "cannot find the cache folder: neither LOCALAPPDATA nor USERPROFILE is set to a full path";
#endif
std::string pack_dir_for(const std::string & model) { return cache_dir_for("packs", model); }

// Runs a program to its end, its output on this process's stderr; its exit code (-1: not started or killed).
int run_to_end(const std::string & exe, const std::vector<std::string> & args) {
#ifdef _WIN32
    return strata_frontend::win::run_to_end(exe, args);
#else
    const pid_t pid = ::fork();
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        ::dup2(STDERR_FILENO, STDOUT_FILENO);
        std::vector<char *> argv;
        argv.push_back(const_cast<char *>(exe.c_str()));
        for (const std::string & a : args) {
            argv.push_back(const_cast<char *>(a.c_str()));
        }
        argv.push_back(nullptr);
        ::execv(exe.c_str(), argv.data());
        ::_exit(127);
    }
    int st = 0;
    while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#endif
}

std::string first_runnable(const std::vector<std::string> & candidates) {
    for (const std::string & c : candidates) {
        if (file_exists(c)) {
            return c;
        }
    }
    return std::string();
}

// The pack's experts: its layers and experts a layer, and their bytes, from native_experts.txt's header line
// ("... (n_expert 512, total 50292326400; ...") and its layer lines.
bool pack_shape(const std::string & dir, uint32_t & layers, uint32_t & experts, uint64_t & total) {
    std::string t;
    if (!strata_frontend::read_file(dir + "/native_experts.txt", t)) {
        return false;
    }
    unsigned long long ne = 0, tot = 0;
    const size_t at = t.find("(n_expert ");
    if (at == std::string::npos || std::sscanf(t.c_str() + at, "(n_expert %llu, total %llu", &ne, &tot) != 2) {
        return false;
    }
    layers = 0;
    size_t pos = 0;
    while (pos < t.size()) {
        const size_t eol = t.find('\n', pos);
        const std::string line = t.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
        if (!line.empty() && line[0] != '#') {
            ++layers;
        }
        if (eol == std::string::npos) {
            break;
        }
        pos = eol + 1;
    }
    experts = (uint32_t) ne;
    total = tot;
    return layers > 0 && experts > 0;
}

// The RAM this start can count on: MemAvailable, lowered to the room under the tightest cgroup v2 memory.max of this
// process's group and its ancestors (a container's, or a systemd unit's MemoryMax), that room being the limit less
// what the group holds that is not clean, inactive file cache (strata reads it the same way, expert_source.cpp).
uint64_t mem_available_bytes() {
#ifdef _WIN32
    return strata_frontend::win::mem_available();
#else
    std::string m;
    if (!strata_frontend::read_file("/proc/meminfo", m)) {
        return 0;
    }
    const size_t at = m.find("MemAvailable:");
    uint64_t avail = at == std::string::npos ? 0 : (uint64_t) std::strtoull(m.c_str() + at + 13, nullptr, 10) * 1024ULL;
    std::string self;
    if (avail == 0 || !strata_frontend::read_file("/proc/self/cgroup", self)) {
        return avail;
    }
    const size_t v2 = self.rfind("0::/");
    if (v2 == std::string::npos) {
        return avail;
    }
    std::string rel = self.substr(v2 + 3);
    rel = rel.substr(0, rel.find('\n'));
    for (int up = 0; up < 64; ++up) {
        const std::string g = "/sys/fs/cgroup" + (rel == "/" ? std::string() : rel);
        std::string max, stat;
        if (strata_frontend::read_file(g + "/memory.max", max) && max.rfind("max", 0) != 0 &&
            strata_frontend::read_file(g + "/memory.stat", stat)) {
            const uint64_t limit = std::strtoull(max.c_str(), nullptr, 10);
            std::string cur;
            const uint64_t used = strata_frontend::read_file(g + "/memory.current", cur) ? std::strtoull(cur.c_str(), nullptr, 10) : limit;
            const size_t ia = stat.find("\ninactive_file ");
            const uint64_t clean = ia == std::string::npos ? 0 : std::strtoull(stat.c_str() + ia + 15, nullptr, 10);
            const uint64_t held = used > clean ? used - clean : 0;
            avail = std::min<uint64_t>(avail, limit > held ? limit - held : 0);
        }
        if (rel == "/" || rel.empty()) {
            break;
        }
        const size_t slash = rel.rfind('/');
        rel = slash == 0 || slash == std::string::npos ? "/" : rel.substr(0, slash);
    }
    return avail;
#endif
}

// The profile for a model of this shape: one shipped in a data/ folder beside the programs (the first, by name, whose
// header says these layers and experts), else a plain one written into the pack.
std::string profile_for(const std::vector<std::string> & dirs, const std::string & pack_dir, uint32_t layers,
                        uint32_t experts, std::string & note, std::string & err) {
    for (const std::string & d : dirs) {
#ifdef _WIN32
        std::vector<std::string> all, names;
        if (!strata_frontend::win::list_names(d, all)) {
            continue;
        }
        for (const std::string & n : all) {
            if (n.rfind("expert-profile", 0) == 0 && n.size() > 4 && n.compare(n.size() - 4, 4, ".bin") == 0) {
                names.push_back(n);
            }
        }
#else
        DIR * dp = ::opendir(d.c_str());
        if (dp == nullptr) {
            continue;
        }
        std::vector<std::string> names;
        while (const dirent * e = ::readdir(dp)) {
            const std::string n = e->d_name;
            if (n.rfind("expert-profile", 0) == 0 && n.size() > 4 && n.compare(n.size() - 4, 4, ".bin") == 0) {
                names.push_back(n);
            }
        }
        ::closedir(dp);
#endif
        std::sort(names.begin(), names.end());
        for (const std::string & n : names) {
            if (strata_frontend::profile_fits(d + "/" + n, layers, experts)) {
                return d + "/" + n;
            }
        }
    }
    const std::string plain = pack_dir + "/expert-profile-plain.bin";
    if (!strata_frontend::profile_fits(plain, layers, experts) &&
        !strata_frontend::write_plain_profile(plain, layers, experts, err)) {
        return std::string();
    }
    note = "no expert profile of this model's shape (" + std::to_string(layers) + " x " + std::to_string(experts) +
           ") is beside the programs: a plain one (" + plain + "), and the engine learns the rest as it runs";
    return plain;
}

// Everything route_engine() is told, for a model only `strata` runs; the pack is made here when it is missing or was
// made from other files. False with `err` when the start cannot go ahead.
bool strata_facts(const std::string & model, uint32_t splits, const std::string & engine_exe,
                  strata_frontend::RouteFacts & f, std::vector<std::string> & notes, std::string & err) {
    using namespace strata_frontend;
    const std::string here = dir_name(engine_exe), up = dir_name(here), self = self_dir();
    f.sibling_strata = first_runnable({here + "/" + exe_file("strata")});
    if (f.sibling_strata.empty()) {
        return true;   // route_engine says what is missing
    }
    std::vector<std::string> files;
    std::vector<ShardStamp> stamps;
    if (!model_shards(model, splits, files, err) || !stamp_shards(files, stamps, err)) {
        return false;
    }
    f.pack_dir = pack_dir_for(model);
#ifdef _WIN32
    if (f.pack_dir.empty()) {
        err = kNoCacheFolder;
        return false;
    }
#endif
    if (!pack_ready(f.pack_dir, stamps)) {
        const std::string pack_exe = exe_file("strata-pack");
        const std::string packer = first_runnable({self + "/" + pack_exe, here + "/" + pack_exe, up + "/" + pack_exe});
        if (packer.empty()) {
            err = "the model needs a pack for strata and there is no strata-pack beside " + self + " or " + here;
            return false;
        }
        if (!make_dirs(f.pack_dir)) {
            err = "cannot create " + f.pack_dir;
            return false;
        }
        remove_file(f.pack_dir + "/pack-source.txt");
        std::fprintf(stderr, "unbiased-strata: making the pack strata reads for %s in %s (once for these files)\n",
                     base_name(model).c_str(), f.pack_dir.c_str());
        const int rc = run_to_end(packer, {"--gguf", model, "--out", f.pack_dir, "--compat-bf16"});
        if (rc != 0) {
            err = "strata-pack could not make the pack (exit " + std::to_string(rc) + "; its messages are above)";
            return false;
        }
        if (!write_file_atomic(f.pack_dir + "/pack-source.txt", stamp_text(stamps), err)) {
            return false;
        }
    }
    uint32_t layers = 0, experts = 0;
    uint64_t total = 0;
    if (!pack_shape(f.pack_dir, layers, experts, total)) {
        err = "the pack in " + f.pack_dir + " has no readable native_experts.txt";
        return false;
    }
    std::string note;
    f.profile = profile_for({self + "/data", dir_name(self) + "/data", here + "/data", up + "/data"}, f.pack_dir,
                            layers, experts, note, err);
    if (f.profile.empty()) {
        return false;
    }
    if (!note.empty()) {
        notes.push_back(note);
    }
    // the experts held in RAM only where they fit with room to spare; otherwise read from the GGUF in place
    const uint64_t avail = mem_available_bytes();
    f.mmap_experts = avail == 0 || total > avail / 4 * 3;
    // the expert cache: what the GPU has free once the weights and the context's cache are in, less a reserve that
    // strata's auto-setup chooses for this GPU (the 1,200 MiB this front end fixed for a GPU that shares the system's
    // memory is now strata's, include/strata/program/auto_setup.hpp). Options that give --vram-reserve-mib keep theirs.
    f.expert_cache = "auto";
    return true;
}

// The MTP draft layer for `--draft-model FILE` (Qwen3.8's, as a GGUF of its own: Unsloth's mtp-*.gguf): the files
// `strata --mtp` reads, made with strata-mtp in the user's cache folder the first time and again only when the file
// changes, as the pack is. Only a file the options name is used. Sets f.mtp_dir, or f.mtp_why when the file is not
// used; route_engine says which. Never stops the start: without the draft layer strata guesses from repeats. (strata
// itself stops when the layer leaves no expert-cache slot on a GPU that shares system memory: generate.cpp says what
// makes room, a smaller --vram-reserve-mib first.)
// Whether a GGUF carries an in-file nextn/MTP layer (`<arch>.nextn_predict_layers > 0`).
bool read_model_has_nextn(const std::string & path, const std::string & arch) {
    gguf_init_params gp{ /* no_alloc */ true, /* ctx */ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), gp);
    if (g == nullptr) return false;
    bool has = false;
    const std::string key = arch + ".nextn_predict_layers";
    const int64_t k = gguf_find_key(g, key.c_str());
    if (k >= 0) {
        const enum gguf_type kt = gguf_get_kv_type(g, k);
        if (kt == GGUF_TYPE_UINT32) has = gguf_get_val_u32(g, k) > 0;
        else if (kt == GGUF_TYPE_INT32) has = gguf_get_val_i32(g, k) > 0;
        else if (kt == GGUF_TYPE_UINT64) has = gguf_get_val_u64(g, k) > 0;
        else if (kt == GGUF_TYPE_INT64) has = gguf_get_val_i64(g, k) > 0;
    }
    gguf_free(g);
    return has;
}

void strata_mtp_facts(const std::vector<std::string> & engine_args, const std::string & engine_exe,
                      strata_frontend::RouteFacts & f) {
    using namespace strata_frontend;
    std::string file;
    for (size_t i = 0; i < engine_args.size(); ++i) {
        if (engine_args[i] == "--draft-model" && has_value(engine_args, i)) {
            file = engine_args[i + 1];
        }
        if (engine_args[i] == "--no-draft") {
            return;   // off, as in strata-poly
        }
    }
    bool embedded = false;
    if (file.empty()) {
        if (!f.model.empty() && read_model_has_nextn(f.model, f.arch)) {
            file = f.model;
            embedded = true;
        } else {
            return;
        }
    }
    std::string arch, err;
    uint32_t splits = 1;
    if (!read_model_head(file, arch, splits, err)) {
        f.mtp_why = err;
        return;
    }
    if (arch != "qwen4exp" || (!embedded && splits != 1)) {
        f.mtp_why = file + " is not a draft layer for this model: strata reads a one-file 'qwen4exp' GGUF of it, and "
                    "this is '" + arch + "'" + (splits != 1 ? " in " + std::to_string(splits) + " files" : std::string());
        return;
    }
    // No draft vocabulary (data/draft_vocab.bin): without one the draft layer uses the model's own output head (3 MiB
    // more, against 217 MiB for the subset head), which on the Steam Deck (32K, a 1,024 MiB reserve, two interleaved
    // runs each, 13 November 2026) left 406 expert-cache slots against 322 and 768-token prompt chunks against 512,
    // wrote 4.08-4.15, 3.57-3.59 and 3.58-3.59 tokens/s against 3.89-3.96, 3.65-3.69 and 3.46-3.50, and peaked at the
    // same 7,368 MiB of GPU memory. A folder made with one (which an earlier build did) has another stamp and is made
    // again without it.
    std::vector<std::string> mtp_files;
    if (embedded && splits > 1) {
        if (!model_shards(file, splits, mtp_files, err)) {
            f.mtp_why = err;
            return;
        }
    } else {
        mtp_files.push_back(file);
    }
    std::vector<ShardStamp> stamp;
    if (!stamp_shards(mtp_files, stamp, err)) {
        f.mtp_why = err;
        return;
    }
    const std::string dir = cache_dir_for("mtp", file);
#ifdef _WIN32
    if (dir.empty()) {
        f.mtp_why = kNoCacheFolder;
        return;
    }
#endif
    if (mtp_ready(dir, stamp)) {
        f.mtp_dir = dir;
        f.mtp_embedded = embedded;
        return;
    }
    const std::string here = dir_name(engine_exe), up = dir_name(here), self = self_dir();
    const std::string mtp_exe = exe_file("strata-mtp");
    const std::string maker = first_runnable({self + "/" + mtp_exe, here + "/" + mtp_exe, up + "/" + mtp_exe});
    if (maker.empty()) {
        f.mtp_why = "there is no strata-mtp beside " + self + " or " + here + " to make its files";
        return;
    }
    if (!make_dirs(dir)) {
        f.mtp_why = "cannot create " + dir;
        return;
    }
    // what files of another draft GGUF left: strata-mtp writes only into a folder without them
    for (const char * n : {"mtp-source.txt", "dense.txt", "dense.bin", "experts.bin", "draft_vocab.bin", "strata-mtp.json"}) {
        remove_file(dir + "/" + n);
        remove_file(dir + "/" + n + ".tmp");
    }
    std::fprintf(stderr, "unbiased-strata: making the MTP draft layer's files for %s in %s (once for this file)\n",
                 base_name(file).c_str(), dir.c_str());
    const int rc = run_to_end(maker, {"--gguf", file, "--out", dir});
    if (rc != 0) {
        f.mtp_why = "strata-mtp could not make its files (exit " + std::to_string(rc) + "; its messages are above)";
        return;
    }
    if (!write_file_atomic(dir + "/mtp-source.txt", stamp_text(stamp), err)) {
        f.mtp_why = err;
        return;
    }
    f.mtp_dir = dir;
    f.mtp_embedded = embedded;
}

// --plan (Pro-Strata, 20 November 2026; the contract is src/poly/kv_rules.hpp's, kv_plan_lines): what the engine this
// front end would start takes for the model, for a program that sets its options (PROMPIT's KV QUANT and CACHE BIAS).
// Only the model's header is read: no pack or draft layer is made (strata_facts and strata_mtp_facts are not called), and
// neither llama.cpp, the HTTP server nor a device is touched. A model strata-poly runs is answered by strata-poly's own
// --plan, which this process becomes (its lines and its exit code are the answer); a model only `strata` runs is answered
// here (engine_route.hpp, strata_plan). 0 for any answer, a refusal included; 2 when the model cannot be read.
int print_plan(const std::string & engine_exe, const std::vector<std::string> & engine_args,
               const std::vector<char *> & llama_argv) {
    using namespace strata_frontend;
    if (program_name(engine_exe) != "strata-poly") {
        std::fprintf(stderr, "unbiased-strata: --plan is answered for --engine strata-poly, which routes; %s is not it\n",
                     engine_exe.c_str());
        return 2;
    }
    RouteFacts f;
    f.requested = engine_exe;
    // the model: the engine's own (--model after `--`), as a start reads it, else this program's -m
    for (size_t i = 0; i + 1 < engine_args.size(); ++i) {
        if (engine_args[i] == "--model") {
            f.model = engine_args[i + 1];
        }
    }
    for (size_t i = 1; f.model.empty() && i < llama_argv.size(); ++i) {
        const std::string a = llama_argv[i];
        if ((a == "-m" || a == "--model") && i + 1 < llama_argv.size()) {
            f.model = llama_argv[i + 1];
        } else if (a.rfind("--model=", 0) == 0) {
            f.model = a.substr(8);
        }
    }
    if (f.model.empty()) {
        usage();
        return 2;
    }
    uint32_t splits = 1;
    std::string err;
    if (!read_model_head(f.model, f.arch, splits, err)) {
        std::fprintf(stderr, "unbiased-strata: %s\n", err.c_str());
        return 2;
    }
    if (!strata_only_arch(f.arch)) {
        std::vector<std::string> args = {engine_exe, "--plan"};
        args.insert(args.end(), engine_args.begin(), engine_args.end());
#ifdef _WIN32
        // no exec on Windows (_execv starts a new process and ends this one at once, so this program's caller would
        // read exit 0 before the answer exists): strata-poly runs as a child on this console, and its code is ours
        std::fflush(stdout);
        std::fflush(stderr);
        DWORD code = 0;
        std::string run_err;
        if (!strata_frontend::win::run_inherit(engine_exe, args, code, run_err)) {
            std::fprintf(stderr, "unbiased-strata: cannot run %s: %s\n", engine_exe.c_str(), run_err.c_str());
            return 2;
        }
        return (int) code;
#else
        std::vector<char *> argv;
        for (std::string & a : args) {
            argv.push_back(a.data());
        }
        argv.push_back(nullptr);
        std::fflush(stdout);
        std::fflush(stderr);
        ::execv(engine_exe.c_str(), argv.data());
        std::fprintf(stderr, "unbiased-strata: cannot run %s: %s\n", engine_exe.c_str(), std::strerror(errno));
        return 2;
#endif
    }
    f.sibling_strata = first_runnable({dir_name(engine_exe) + "/" + exe_file("strata")});   // strata_facts' own rule
    for (const std::string & line : strata_plan(f, engine_args)) {
        std::printf("%s\n", line.c_str());
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
#ifdef _WIN32
    // the arguments in UTF-8 (argv is in the ANSI code page): a model path with any character arrives whole
    std::vector<std::string> u8_args = strata_frontend::win::utf8_argv();
    std::vector<char *> u8_argv;
    for (std::string & a : u8_args) {
        u8_argv.push_back(a.data());
    }
    u8_argv.push_back(nullptr);
    if (!u8_args.empty()) {
        argc = (int) u8_args.size();
        argv = u8_argv.data();
    }
#endif
    std::setlocale(LC_NUMERIC, "C");
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif

    // split: ours (--engine), llama-server's, and after `--` the engine's
    std::string engine_exe;
    std::vector<std::string> engine_args;
    std::vector<char *> llama_argv;
    bool mmproj_gpu = false; // the vision encoder on the card: only where the engine leaves room (a 48 GB card)
    long picture_cache = 64; // --picture-cache N: encoded pictures kept for the turns that resend them
    bool plan = false;       // --plan: say what the engine would take (print_plan), start nothing
    llama_argv.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--") {
            for (++i; i < argc; ++i) {
                if (std::strcmp(argv[i], "--plan") == 0) {
                    plan = true;   // the same ask on the engine's side; print_plan passes it on itself
                    continue;
                }
                engine_args.push_back(argv[i]);
            }
            break;
        }
        if (a == "--engine") {
            if (i + 1 >= argc) { usage(); return 2; }
            engine_exe = argv[++i];
            continue;
        }
        if (a.rfind("--engine=", 0) == 0) {
            engine_exe = a.substr(9);
            continue;
        }
        if (a == "--mmproj-gpu") {
            mmproj_gpu = true;
            continue;
        }
        if (a == "--plan") {
            plan = true;
            continue;
        }
        if (a == "--picture-cache") {
            if (i + 1 >= argc) { usage(); return 2; }
            picture_cache = std::strtol(argv[++i], nullptr, 10);
            if (picture_cache < 0) { usage(); return 2; }
            continue;
        }
        llama_argv.push_back(argv[i]);
    }
    if (engine_exe.empty()) {
        usage();
        return 2;
    }
    if (strata_frontend::is_bare_name(engine_exe)) {
        const std::string beside = self_dir() + "/" + strata_frontend::exe_file(engine_exe);
        if (file_exists(beside)) {
            engine_exe = beside;
        }
    }
#ifdef _WIN32
    if (!file_exists(engine_exe) && file_exists(strata_frontend::exe_file(engine_exe))) {
        engine_exe = strata_frontend::exe_file(engine_exe);   // a path given without its .exe
    }
#endif
    if (!file_exists(engine_exe)) {
        std::fprintf(stderr, "unbiased-strata: engine not found or not executable: %s\n", engine_exe.c_str());
        return 2;
    }
    if (plan) {
        return print_plan(engine_exe, engine_args, llama_argv);
    }

    common_params params;
    common_init();
    server_stream_session_manager_start();

    if (!common_params_parse((int) llama_argv.size(), llama_argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    // llama-server encodes images on the GPU unless --no-mmproj-offload; here the card is the engine's, so the
    // encoder runs on the CPU unless --mmproj-gpu asks for the card (upstream PolyStrata's choice as well)
    params.mmproj_use_gpu = mmproj_gpu;
    if (params.model.path.empty()) {
        std::fprintf(stderr, "unbiased-strata: -m <model.gguf> is required (the vocabulary and chat template come from it)\n");
        return 2;
    }
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    strata_context ctx_server;
    ctx_server.set_picture_cache((size_t) picture_cache, (size_t) 1 << 30);
    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // routes first (handlers are not called until is_ready), then the engine (forked before any thread exists),
    // then the HTTP thread, which answers /health with 503 while the engine loads
    ctx_server.init_routes(ctx_http);

    // llama-server's -np / --parallel N (when explicitly > 1) forwards to the engine's --batch N unless already set
    if (params.n_parallel > 1) {
        bool has_batch = false;
        for (const std::string & a : engine_args) {
            if (a == "--batch" || a == "--slots") {
                has_batch = true;
                break;
            }
        }
        if (!has_batch) {
            engine_args.push_back("--batch");
            engine_args.push_back(std::to_string(params.n_parallel));
        }
    }

    // the engine for this model (engine_route.hpp): a model only `strata` runs, given to strata-poly, goes to the
    // `strata` beside it, with its pack made first if it is missing
    std::string err;
    strata_frontend::RouteFacts facts;
    facts.requested = engine_exe;
    facts.model = params.model.path;
    facts.vision = !params.mmproj.path.empty();   // the projector loads below (strata_context.cpp, init_vision)
    if (const char * sm = std::getenv("STRATA_PREFILL_STREAM_MIN")) {   // the operator's, kept (engine_route.hpp)
        facts.stream_min_set = true;
        facts.stream_min_env = sm;
    }
#if defined(__linux__)
    facts.linux_host = true;   // strata's unbuffered prompt reads exist here only (engine_route.hpp)
#elif defined(_WIN32)
    facts.windows_host = true;   // strata's unbuffered file tier, in its RAM-budget mode (engine_route.hpp)
#endif
    if (const char * pd = std::getenv("STRATA_PROMPT_DIRECT")) {   // the operator's, kept (engine_route.hpp)
        facts.prompt_direct_set = true;
        facts.prompt_direct_env = pd;
    }
    if (std::getenv("STRATA_BATCH_GDN_GROUPS") != nullptr) {
        facts.batch_gdn_groups_set = true;
    }
    for (size_t i = 0; i + 1 < engine_args.size(); ++i) {
        if (engine_args[i] == "--model") {
            facts.model = engine_args[i + 1];   // the engine's own model, when it is given one
        }
    }
    std::vector<std::string> route_notes;
    uint32_t splits = 1;
    if (strata_frontend::program_name(engine_exe) == "strata-poly") {
        if (!read_model_head(facts.model, facts.arch, splits, err)) {
            SRV_ERR("%s\n", err.c_str());
            return 1;
        }
        if (strata_frontend::strata_only_arch(facts.arch) && !strata_facts(facts.model, splits, engine_exe, facts, route_notes, err)) {
            SRV_ERR("%s\n", err.c_str());
            return 1;
        }
        if (strata_frontend::strata_only_arch(facts.arch) && !facts.sibling_strata.empty()) {
            strata_mtp_facts(engine_args, engine_exe, facts);
        }
    }
    const strata_frontend::Route route = strata_frontend::route_engine(facts, engine_args);
    if (!route.error.empty()) {
        SRV_ERR("%s\n", route.error.c_str());
        return 1;
    }
    for (const std::string & n : route_notes) {
        std::fprintf(stderr, "unbiased-strata: %s\n", n.c_str());
    }
    for (const std::string & n : route.notes) {
        std::fprintf(stderr, "unbiased-strata: %s\n", n.c_str());
    }
    if (route.routed) {
        std::string line = route.engine;
        for (const std::string & a : route.args) {
            line += " " + a;
        }
        std::fprintf(stderr, "unbiased-strata: a %s model, which strata-poly does not run: started as %s\n",
                     facts.arch.c_str(), line.c_str());
    }
    for (const auto & [k, v] : route.env) {
        const char * have = std::getenv(k.c_str());
        std::fprintf(stderr, "unbiased-strata: %s=%s%s\n", k.c_str(), have ? have : v.c_str(),
                     have ? " (already set, kept)" : "");
    }
    if (!ctx_server.start_engine(params, route.engine, route.args, route.env, route.poly, err)) {
        SRV_ERR("could not start the engine: %s\n", err.c_str());
        return 1;
    }

    auto clean_up = [&]() {
        SRV_INF("%s", "cleaning up before exit...\n");
        server_stream_session_manager_stop();
        ctx_http.stop();
        ctx_server.terminate();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }

    if (!ctx_server.load(params, err)) {
        SRV_ERR("%s\n", err.c_str());
        clean_up();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        return 1;
    }
    ctx_http.is_ready.store(true);
    SRV_INF("listening on %s, context %lld tokens\n", ctx_http.listening_address.c_str(), ctx_server.n_ctx());

    shutdown_handler = [&](int) {
        ctx_server.terminate();
    };
#ifdef _WIN32
    ::SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
#else
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT,  &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#endif

    // the engine's exit ends this process too, with a non-zero code, so a unit with Restart=on-failure brings both
    // back. A replacement engine is not forked from this multithreaded process (UnbiasedStrata 1 main.cpp:873).
    std::atomic<bool> engine_died{false};
    std::atomic<bool> stop_supervisor{false};
    std::thread supervisor([&]() {
        std::string why;
        while (!stop_supervisor) {
            if (ctx_server.engine_exited(why)) {
                SRV_ERR("%s; shutting down so the service manager can restart\n", why.c_str());
                engine_died = true;
                ctx_server.terminate();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });

    ctx_server.start_loop(); // blocks until terminate()

    stop_supervisor = true;
    supervisor.join();
    clean_up();
    if (ctx_http.thread.joinable()) {
        ctx_http.thread.join();
    }
    return engine_died ? 1 : 0;
}
