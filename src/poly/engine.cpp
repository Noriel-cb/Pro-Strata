// src/poly/engine.cpp - see the header.  What every architecture shares: the files, the weights' way to VRAM, the
// routed experts (the cache, the CPU, a prompt batch), the sequence's state, and the calls that feed tokens.
#include "engine.hpp"
#include "stage_copy.hpp"

#include "deepseek4.hpp"
#include "gemma4.hpp"
#include "glm5next.hpp"
#include "kolibri1.hpp"
#include "inkling2.hpp"
#include "inkling2_kernels.hpp"
#include "lfm2moe.hpp"
#include "nemochonk.hpp"
#include "flint.hpp"
#include "mmq.hpp"
#include "profile.hpp"
#include "qwen35.hpp"
#include "runtime.hpp"
#include "tight.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/primo/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/core/conversation_memory.hpp"
#include "strata/gpu/metal.hpp"
#endif
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include "ggml.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <immintrin.h>
#include <new>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#ifdef __linux__
#include <sched.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif
#if defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace strata::poly {
namespace {

void drop_file_pages(const void* p, size_t n) {
#if defined(__APPLE__)
    constexpr uintptr_t kPage = 16384;
    const uintptr_t a = ((uintptr_t) p + kPage - 1) & ~(kPage - 1);
    const uintptr_t b = ((uintptr_t) p + n) & ~(kPage - 1);
    if (b > a) (void) msync((void*) a, b - a, MS_INVALIDATE);
#else
    (void) p;
    (void) n;
#endif
}

// A launch's tiles are as wide as the most rows one of its matrices has, up to 128, and every matrix in it
// computes whole tiles.  So a prompt batch's cached experts go by how many rows they have (moe_rows()): a launch
// for the experts of up to 32 rows, one for those of up to 128, and one for the experts with more.  Narrower
// widths saved less work than their launches cost.
constexpr int kTile[] = {32, 128};
constexpr int kClasses = (int) (sizeof(kTile) / sizeof(kTile[0])) + 1;
constexpr int kMaxStagedTiles = 8;   // the most size classes STRATA_POLY_STAGED_TILES makes of the staged experts

int tile_class(int rows) {
    int c = 0;
    while (c < kClasses - 1 && rows > kTile[c]) ++c;
    return c;
}

// A container's CPU quota is not in the affinity mask: a 25-CPU pod on a 208-thread host shows 208.
// `quota` is set when there is one.
int usable_cpus(bool* quota_set = nullptr) {
    long long n = (long long) std::thread::hardware_concurrency();
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) n = CPU_COUNT(&set);
    long long quota = -1, period = 0;
    if (FILE* f = std::fopen("/sys/fs/cgroup/cpu.max", "r")) {   // "max 100000" when there is no quota
        if (std::fscanf(f, "%lld %lld", &quota, &period) != 2) quota = -1;
        std::fclose(f);
    } else if (FILE* q = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r")) {
        if (std::fscanf(q, "%lld", &quota) != 1) quota = -1;
        std::fclose(q);
        if (FILE* p = std::fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r")) {
            if (std::fscanf(p, "%lld", &period) != 1) period = 0;
            std::fclose(p);
        }
    }
    if (quota > 0 && period > 0) {
        n = std::min(n, std::max(1LL, quota / period));
        if (quota_set) *quota_set = true;
    }
#else
    (void) quota_set;
#endif
    return (int) std::max(n, 1LL);
}

// The CPU threads when --threads names none: 70% of the usable CPUs, so that the PC's other programs keep the
// rest.  With a thread for every CPU the CPU was 90 to 94% busy while an answer was written, on 16 cores of a
// Xeon beside a card held to 8 GB; 22 threads of 32 left it 66% busy, wrote as fast, and 19 to 23% faster
// beside another program's load on 8 CPUs, since a layer waits for its slowest thread and a thread that has to
// share its CPU is the slowest.  A container with a CPU quota keeps them all: that is a server with no desktop
// to leave CPU to, and GLM 5.3 Flash's CPU experts there take 15 ms a token with 18 threads where 12.8 with 24.
int default_threads() {
    bool quota = false;
    const int n = usable_cpus(&quota);
    return quota ? n : std::max(1, (n * 7 + 5) / 10);
}

// On a machine with several NUMA nodes the file cache's pages are on the node whose CPU read them first, and the
// CPU reads the experts at the speed of memory: from the other node that is slower (29.4 against 22.5 ms of CPU
// experts a token on a two-socket Xeon).  `spans` are the experts in the mapped files.  When most of their pages
// are on one node, and the process may use `threads` CPUs of it, this thread is kept on that node's CPUs, and so
// are the threads it starts from then on.  Returns the node, or -1 when nothing was changed.
int stay_near(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const std::vector<std::string>& files,
              int threads, double& share) {
#ifdef __linux__
    if (access("/sys/devices/system/node/node1", F_OK) != 0) return -1;   // one node
    // A page shows in numa_maps once it is mapped: touch a few thousand, spread over the experts.
    size_t total = 0;
    for (const auto& s : spans) total += s.second;
    const size_t step = std::max<size_t>(total / 4096, 4096);
    volatile uint8_t seen = 0;
    for (const auto& s : spans)
        for (size_t at = 0; at < s.second; at += step) seen = (uint8_t) (seen + s.first[at]);

    std::vector<std::string> real;
    for (const std::string& f : files)
        if (char* r = realpath(f.c_str(), nullptr)) {
            real.emplace_back(r);
            std::free(r);
        }
    std::vector<long long> pages;   // per node, of the model's files
    if (FILE* f = std::fopen("/proc/self/numa_maps", "r")) {
        char* line = nullptr;
        size_t cap = 0;
        while (getline(&line, &cap, f) > 0) {
            const char* file = std::strstr(line, " file=");
            if (!file) continue;
            file += 6;
            const size_t len = std::strcspn(file, " \n");
            bool ours = false;
            for (const std::string& r : real) ours = ours || (r.size() == len && r.compare(0, len, file, len) == 0);
            for (const char* p = file + len; ours && (p = std::strstr(p, " N")) != nullptr; ++p) {
                int node = 0;
                long long n = 0;
                if (std::sscanf(p, " N%d=%lld", &node, &n) != 2 || node < 0 || node > 1023) continue;
                if ((size_t) node >= pages.size()) pages.resize((size_t) node + 1, 0);
                pages[(size_t) node] += n;
            }
        }
        std::free(line);
        std::fclose(f);
    }
    long long all = 0;
    for (long long n : pages) all += n;
    if (all == 0) return -1;
    const int best = (int) (std::max_element(pages.begin(), pages.end()) - pages.begin());
    share = (double) pages[(size_t) best] / (double) all;
    if (share < 0.6) return -1;   // split between the nodes: one is as good as another

    cpu_set_t may, node;
    CPU_ZERO(&node);
    const std::string list = "/sys/devices/system/node/node" + std::to_string(best) + "/cpulist";
    if (FILE* f = std::fopen(list.c_str(), "r")) {   // "52-103,156-207"
        int a = 0, b = 0;
        while (std::fscanf(f, "%d", &a) == 1) {
            b = a;
            int c = std::fgetc(f);
            if (c == '-' && std::fscanf(f, "%d", &b) == 1) c = std::fgetc(f);
            for (int i = a; i <= b && i < CPU_SETSIZE; ++i) CPU_SET(i, &node);
            if (c != ',') break;
        }
        std::fclose(f);
    }
    if (sched_getaffinity(0, sizeof(may), &may) != 0) return -1;
    CPU_AND(&node, &node, &may);
    if (CPU_COUNT(&node) < threads || sched_setaffinity(0, sizeof(node), &node) != 0) return -1;
    return best;
#else
    (void) spans, (void) files, (void) threads, (void) share;
    return -1;
#endif
}

#ifdef _WIN32
// The spans' bytes read through the file cache (16 MiB sequential bursts, or 4 MiB when yielding to SSD inference)
// into a buffer that is thrown away.  A span that is not in the model's files or a read that fails is left to
// map_pages()'s faults.
void read_cached(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
                 const std::atomic<bool>& quit, const std::function<void()>& wait_idle) {
    const size_t kPiece = wait_idle ? (size_t(4) << 20) : (size_t(16) << 20);
    std::vector<HANDLE> files(model.paths().size(), INVALID_HANDLE_VALUE);
    std::vector<uint8_t> buf(kPiece);
    for (const auto& s : spans) {
        const auto [file, off] = model.place(s.first);
        if (file < 0) continue;
        HANDLE& h = files[(size_t) file];
        if (h == INVALID_HANDLE_VALUE)
            h = CreateFileA(model.paths()[(size_t) file].c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) continue;
        for (size_t at = 0; at < s.second && !quit.load(std::memory_order_relaxed); at += kPiece) {
            if (wait_idle) wait_idle();
            if (quit.load(std::memory_order_relaxed)) break;
            OVERLAPPED o{};
            o.Offset = (DWORD) (off + at);
            o.OffsetHigh = (DWORD) ((off + at) >> 32);
            DWORD got = 0;
            if (!ReadFile(h, buf.data(), (DWORD) std::min(kPiece, s.second - at), &got, &o)) break;
        }
    }
    for (HANDLE h : files)
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
}
#endif

size_t page_bytes();

// STRATA_WILLNEED (test, off unless set; Linux): the pages of the mapped files the engine is about to read, asked of
// the kernel first with MADV_WILLNEED, which reads them ahead in large requests.  Without it a page that is not in
// the file cache comes in one fault at a time, 4 KiB a read: on the Steam Deck a 200-token answer took 100,000 to
// 490,000 such faults and waited on the disk 5 to 23% of its time.  Bit 1: before touch_pages() reads a byte of each
// page (the load's map_pages(), the experts kept_ takes in after a long prompt or an upload).  Bit 2: the experts in
// kept_ a call computes on the CPU (pool_take()), and the mapped experts an upload copies (follow_loop()).
int willneed_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_WILLNEED");
        const int m = v ? std::atoi(v) : 0;
        if (m) std::fprintf(stderr, "strata-poly: STRATA_WILLNEED=%d: mapped experts asked for ahead (%s%s)\n", m,
                            m & 1 ? "touches" : "", (m & 3) == 3 ? ", calls and uploads" : m & 2 ? "calls and uploads" : "");
        return m;
    }();
    return mode;
}

void willneed(const uint8_t* p, size_t n) {
#ifdef __linux__
    const size_t page = page_bytes();
    const uintptr_t a = (uintptr_t) p / page * page, b = ((uintptr_t) p + n + page - 1) / page * page;
    if (p && n > 0 && b > a) madvise((void*) a, b - a, MADV_WILLNEED);
#else
    (void) p, (void) n;
#endif
}

// A byte of every page of a span of the mapped files, read: its pages come into this process.
void touch_pages(const uint8_t* p, size_t n) {
    if (willneed_mode() & 1) willneed(p, n);
    volatile uint8_t seen = 0;
    for (size_t at = 0; at < n; at += 4096) seen = (uint8_t) (seen + p[at]);
    if (n > 0) seen = (uint8_t) (seen + p[n - 1]);   // its last page, when it starts in one
}

// The mapped file's pages come into this process's page table as they are first read, a fault every few pages,
// and an expert read through those faults arrives at half the speed: 21.0 against 11.0 ms a token for GLM 5.3
// Flash's CPU experts on the two-socket Xeon, while every expert a token meets is new to the process.  So one
// thread reads a byte of every page of the CPU's experts, once, beside whatever the engine is doing: the 100 GiB of a
// model that the file cache holds take it 4 s.  What the cache does not hold is read from the disk here, not
// while a token waits.
//
// On Windows a fault reads only a few pages from the disk: 1.3 GB/s from a laptop's SSD, so the 10 GiB of experts
// the file cache did not hold took 10 s, and an answer asked meanwhile came at half speed.  The same bytes read
// through the file cache come at 3.2 GB/s (it reads ahead in large requests), and the mapping shares the cache's
// pages, so a second thread reads the spans from the file (read_cached()) while this one touches them: from an
// empty cache it runs ahead and the touches find the pages in memory.  When the cache holds them it only copies
// what it reads, beside the touches.  PrefetchVirtualMemory() returns at once and brings nothing in.
void map_pages(const std::vector<std::pair<const uint8_t*, size_t>>& spans, const Shards& model,
               const std::atomic<bool>& quit, const std::function<void()>& wait_idle) {
#ifdef _WIN32
    std::jthread reader(read_cached, std::cref(spans), std::cref(model), std::cref(quit), std::cref(wait_idle));
#else
    (void) model;
#endif
    const size_t kLook = wait_idle ? (size_t(2) << 20) : (size_t(16) << 20);
    for (const auto& s : spans)
        for (size_t at = 0; at < s.second; at += kLook) {
            if (wait_idle) wait_idle();
            if (quit.load(std::memory_order_relaxed)) return;
            touch_pages(s.first + at, std::min(kLook, s.second - at));
        }
}

// The whole pages of a span of the mapped files leave this process's memory, for what the card has a copy of and
// the CPU does not read.  The file cache keeps them (the standby list on Windows, the page cache on Linux): the
// machine counts them as available and takes them for whatever needs memory, and a read that comes after finds
// them there without the disk.  After a 32K prompt on the laptop the engine held all 15.9 GiB of Qwen3.6's file,
// 4.2 GiB of it dense weights and experts the card had; with those dropped, the 11.7 GiB of experts the CPU reads.
size_t page_bytes() {
    static const size_t page = [] {
#ifdef _WIN32
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
#else
        return (size_t) sysconf(_SC_PAGESIZE);
#endif
    }();
    return page;
}

void drop_pages(const uint8_t* p, size_t n) {
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (!p || b <= a) return;
#ifdef _WIN32
    VirtualUnlock((void*) a, b - a);   // pages that are not locked leave the working set (and it returns FALSE)
#else
    madvise((void*) a, b - a, MADV_DONTNEED);   // a private mapping that is never written reads the file again
#endif
}

// Options::lock_experts: a span's pages locked into RAM, where the file cache cannot hand them to another program,
// reading in the ones it had already dropped; false when the system refuses (Linux past `ulimit -l`, Windows past
// the working-set minimum lock_outside() raised).  Unlocking takes the span's whole pages only: one it shares with
// a neighbour stays as the neighbour has it.
bool lock_pages(const uint8_t* p, size_t n, bool lock) {
    if (lock) {
#ifdef _WIN32
        return VirtualLock((void*) p, n) != 0;
#else
        return mlock(p, n) == 0;
#endif
    }
    const size_t page = page_bytes();
    const uintptr_t a = ((uintptr_t) p + page - 1) / page * page, b = ((uintptr_t) p + n) / page * page;
    if (b <= a) return true;
#ifdef _WIN32
    return VirtualUnlock((void*) a, b - a) != 0;
#else
    return munlock((void*) a, b - a) == 0;
#endif
}

// cuBLAS's libraries: loaded at start, they stayed in the working set after that (135 MiB on the laptop, 68 MiB
// under Linux), though a request runs little of them.  Their pages leave it as drop_pages()'s do, and what a
// request runs comes back from the file cache.  Not the engine's own image: under Linux its code went to the disk
// with MADV_PAGEOUT and came back from it on the next request, 4 ms of a short prompt's 85.
void drop_images() {
#ifdef _WIN32
    const HANDLE self = GetCurrentProcess();
    HMODULE mods[1024];
    DWORD got = 0;
    if (!EnumProcessModules(self, mods, sizeof mods, &got)) return;
    for (DWORD i = 0; i < std::min<DWORD>(got / sizeof(HMODULE), 1024); ++i) {
        char name[MAX_PATH];
        if (!GetModuleBaseNameA(self, mods[i], name, sizeof name) || _strnicmp(name, "cublas", 6) != 0) continue;
        MODULEINFO mi{};
        if (!GetModuleInformation(self, mods[i], &mi, sizeof mi)) continue;
        const uint8_t* p = (const uint8_t*) mi.lpBaseOfDll;
        const uint8_t* end = p + mi.SizeOfImage;
        MEMORY_BASIC_INFORMATION r;
        while (p < end && VirtualQuery(p, &r, sizeof r) == sizeof r) {   // one call a region: they differ in rights
            if (r.State == MEM_COMMIT) VirtualUnlock(r.BaseAddress, r.RegionSize);
            p = (const uint8_t*) r.BaseAddress + r.RegionSize;
        }
    }
#else
    // Their code only: it is never written, so MADV_DONTNEED leaves it in the file cache.  Their other read-only
    // pages may be relocated private copies, which MADV_DONTNEED would throw away.
    FILE* f = std::fopen("/proc/self/maps", "r");
    if (!f) return;
    char line[4352];
    while (std::fgets(line, sizeof line, f)) {
        unsigned long a = 0, b = 0;
        char rights[8] = {};
        if (std::sscanf(line, "%lx-%lx %7s", &a, &b, rights) == 3 && std::strcmp(rights, "r-xp") == 0 &&
            std::strstr(line, "/libcublas"))
            madvise((void*) a, b - a, MADV_DONTNEED);
    }
    std::fclose(f);
#endif
}

// Experts [e0, e1) of L in the mapped file, to f(start, bytes): their gates and ups (one span where the file keeps
// an expert's two in one tensor), and their downs.
template <class F> void expert_bytes(const Layer& L, int e0, int e1, F&& f) {
    const size_t n = (size_t) (e1 - e0);
    f(L.exp_gate + (size_t) e0 * L.gu_stride, n * L.gu_stride);
    if (L.gu_stride == L.gu_bytes && L.u_bytes > 0) f(L.exp_up + (size_t) e0 * L.u_stride, n * L.u_stride);
    f(L.exp_down + (size_t) e0 * L.d_bytes, n * L.d_bytes);
}

// expert_bytes() of each run of L's experts that take() takes, a run of neighbours in one call
template <class P, class F> void expert_runs(const Layer& L, int n_expert, P&& take, F&& f) {
    for (int e = 0; e < n_expert;) {
        if (!take(e)) {
            ++e;
            continue;
        }
        int g = e + 1;
        while (g < n_expert && take(g)) ++g;
        expert_bytes(L, e, g, f);
        e = g;
    }
}

// Profile loading (text "layer expert count" and binary STRP v1) lives in profile.hpp.

void cu_ck(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return;
    const char* s = nullptr;
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string(what) + ": " + (s ? s : "a CUDA driver error"));
}

size_t up_to(size_t n, size_t grain) { return (n + grain - 1) / grain * grain; }

// The largest of n values, as eight maxima side by side: one best-so-far is a chain every compare waits on, and
// a vocabulary is 150,000 values.
constexpr int kLanes = 8;
float largest(const float* x, int n) {
    float mx[kLanes];
    std::fill(mx, mx + kLanes, -INFINITY);
    int i = 0;
    for (; i + kLanes <= n; i += kLanes)
        for (int j = 0; j < kLanes; ++j) mx[j] = std::max(mx[j], x[i + j]);
    float best = -INFINITY;
    for (int j = 0; j < kLanes; ++j) best = std::max(best, mx[j]);
    for (; i < n; ++i) best = std::max(best, x[i]);
    return best;
}

// The CUDA calls of a card's engine go to its card: a split's engines share the caller's thread (but in read()),
// and the card is the thread's.  Back to the caller's card at the end.  One engine alone changes nothing.
class OnCard {
public:
    OnCard(int device, bool split) : split_(split) {
        if (!split_) return;
        cudaGetDevice(&was_);
        cudaSetDevice(device);   // a failure shows in the calls that follow
    }
    ~OnCard() {
        if (split_) cudaSetDevice(was_);
    }
    OnCard(const OnCard&) = delete;
    OnCard& operator=(const OnCard&) = delete;

private:
    bool split_;
    int was_ = 0;
};

// Work on a thread of its own, whose exception wait() throws.  Going out of scope it waits and drops the exception.
class Behind {
public:
    Behind() = default;
    Behind(const Behind&) = delete;
    Behind& operator=(const Behind&) = delete;
    ~Behind() {
        if (th_.joinable()) th_.join();
    }
    void go(std::function<void()> work) {
        th_ = std::thread([this, work = std::move(work)] {
            try {
                work();
            } catch (...) {
                err_ = std::current_exception();
            }
        });
    }
    void wait() {
        if (th_.joinable()) th_.join();
        if (err_) std::rethrow_exception(std::exchange(err_, nullptr));
    }

private:
    std::thread th_;
    std::exception_ptr err_;
};

// The first layer of each card's share of n_layer layers, for Options::layer_split on `cards` cards; empty: no
// split.  "auto" shares the layers' bytes out by each card's free VRAM, less what every card's engine takes beside
// its layers and, on the last card, the output and the draft block.  Then every card caches about the same share
// of its layers' experts, which is where a byte of VRAM on one is worth as much as on another.
std::vector<int> layer_starts(const std::string& split, const Shards& file, int n_layer, int cards) {
    if (split.empty() || cards < 2) return {};
    std::vector<int> starts{0};
    if (split != "auto") {
        for (size_t at = 0; at < split.size();) {
            const size_t comma = std::min(split.find(',', at), split.size());
            const std::string s = split.substr(at, comma - at);
            char* end = nullptr;
            const long v = std::strtol(s.c_str(), &end, 10);
            // the last card keeps two layers at least: Gemma 4's draft model reads the last two layers' caches
            if (s.empty() || *end || v <= starts.back() || v > n_layer - 2)
                throw std::runtime_error("--layer-split " + split + ": the first layer of each later card, rising, "
                                         "between 1 and " + std::to_string(n_layer - 2) + " (\"auto\" shares them "
                                         "out by each card's free VRAM)");
            starts.push_back((int) v);
            at = comma + 1;
        }
        if ((int) starts.size() > cards)
            throw std::runtime_error("--layer-split " + split + " is for " + std::to_string(starts.size()) +
                                     " cards; this process sees " + std::to_string(cards));
        return starts;
    }
    if (n_layer < 2 * cards) throw std::runtime_error("the model has too few layers to split them on " + std::to_string(cards) + " cards");
    std::vector<double> before((size_t) n_layer + 1, 0.0);   // the bytes of the layers before each one
    double head = 0;
    file.each([&](const TensorInfo& t) {
        int il = -1;
        if (std::sscanf(t.name.c_str(), "blk.%d.", &il) == 1 && il >= 0 && il < n_layer)
            before[(size_t) il + 1] += (double) file.payload(t);
        else if (il >= n_layer || t.name == "output.weight")   // the draft block, the output
            head += (double) file.payload(t);
    });
    if (!file.find("output.weight") && file.find("token_embd.weight"))   // the output is the token table
        head += (double) file.payload(*file.find("token_embd.weight"));
    for (int il = 0; il < n_layer; ++il) before[(size_t) il + 1] += before[(size_t) il];
    constexpr double kBeside = 1.5 * double(1ull << 30);   // scratch, the staging buffer and the reserve, about
    std::vector<double> room((size_t) cards);
    double all_room = 0;
    for (int d = 0; d < cards; ++d) {
        size_t free_b = 0, total_b = 0;
        ck(cudaSetDevice(d), "cudaSetDevice");
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        room[(size_t) d] = std::max((double) free_b - kBeside - (d == cards - 1 ? head : 0.0), double(1ull << 28));
        all_room += room[(size_t) d];
    }
    double share = 0;
    for (int d = 1; d < cards; ++d) {
        share += room[(size_t) d - 1] / all_room;
        int il = starts.back() + 1;   // card d starts where the layers before it pass the cards before it's share
        while (il < n_layer - 2 * (cards - d) && before[(size_t) il] < share * before[(size_t) n_layer]) ++il;
        starts.push_back(il);
    }
    return starts;
}

// Whether this device is a GPU that shares the system's memory (cudaDeviceProp::integrated: an APU such as the Steam
// Deck's), asked once per device.  Not known counts as a card of its own.
bool shares_memory() {
    static int known[64] = {};   // 0 not asked yet, 1 its own memory, 2 the system's
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (known[dev] == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        known[dev] = p.integrated != 0 ? 2 : 1;
    }
    return known[dev] == 2;
}

// The reserve on a GPU that shares the system's memory, kept whole after the first request (mind_card_vram()): the
// Steam Deck's settings of 7 November 2026 (Qwen3.6 35B-A3B at 16K to 32K, GTT at most 6,557 of 8,192 MiB) and what
// PROMPIT's VRAM RESERVE Auto passes there.  With the thirty-second below, Gemma 4 26B-A4B took the Deck's GTT to
// 7,831 MiB in 8 s (16 November 2026); with 2,048 it peaked at 6,349.
constexpr int kSharedReserveMib = 2048;

// The reserve when none is asked for: a thirty-second of the card, 256 to 768 MiB.  When the machine's RAM is
// tight for the model, a sixteenth, 512 to 1,024: on an 8 GB laptop with 32 GB, Ornith's APEX-I-Quality (23 GB)
// read a 24,000-token prompt at 1,392 and 1,138 tokens/s with 256 MiB kept free and at 1,532 and 1,451 with 512,
// in turns with the build that kept 512 (1,496 and 1,311); the smaller files read as fast either way.  Under
// Windows what the card is short of moves to the system's RAM, which the file then has less of.  A GPU that shares
// the system's memory keeps kSharedReserveMib.
int default_reserve_mib(size_t total_b, bool ram_tight) {
    if (shares_memory()) return kSharedReserveMib;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
    // Under Windows WDDM CUDA on >= 15 GiB cards, VidMm silently demotes CUDA allocations to shared host RAM
    // (~1.7x-10x slowdown) when total VRAM exceeds ~88-90% of dedicated capacity. Keep 12.5% clamped [2048, 2560] MiB
    // (2048 on 16 GB, 2560 on 20+ GB); STRATA_WDDM_CUDA_RESERVE_MIB or --vram-reserve-mib N overrides.
    if (total_b >= (15ULL << 30)) {
        static const int env_res = [] {
            const char* v = std::getenv("STRATA_WDDM_CUDA_RESERVE_MIB");
            if (!v || !*v) return -1;
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            return (end != v && parsed >= 0) ? (int) std::min<long>(parsed, 1L << 20) : -1;
        }();
        const int max_res = (int) (total_b >> 21);   // never reserve more than half of dedicated VRAM
        return env_res >= 0 ? std::min(env_res, max_res)
                            : std::min(2560, std::max(2048, (int) ((total_b >> 20) / 8)));
    }
#endif
    if (ram_tight) return (int) std::clamp<size_t>(total_b >> 24, 512, 1024);
    return (int) std::clamp<size_t>(total_b >> 25, 256, 768);
}

#ifdef __linux__
// A cgroup's memory limit is not in /proc/meminfo: a container, or a systemd scope, with one shows the host's RAM.
// The room under the tightest limit on the way to the root: each limit less what its group holds that the kernel
// cannot drop (its file pages it can).  SIZE_MAX when no group has a limit.
size_t cgroup_room() {
    std::string path;
    if (FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f))
            if (std::strncmp(line, "0::", 3) == 0) {
                path = line + 3;
                break;
            }
        std::fclose(f);
    }
    while (!path.empty() && path.back() == '\n') path.pop_back();
    if (path.empty() || path[0] != '/') return SIZE_MAX;   // cgroup v1 only
    size_t room = SIZE_MAX;
    for (;;) {
        const std::string dir = "/sys/fs/cgroup" + (path == "/" ? std::string() : path);
        unsigned long long max = 0, cur = 0, file = 0;
        bool limited = false;   // "max" when there is no limit
        if (FILE* f = std::fopen((dir + "/memory.max").c_str(), "r")) {
            limited = std::fscanf(f, "%llu", &max) == 1;
            std::fclose(f);
        }
        if (limited) {
            if (FILE* f = std::fopen((dir + "/memory.current").c_str(), "r")) {
                if (std::fscanf(f, "%llu", &cur) != 1) cur = 0;
                std::fclose(f);
            }
            if (FILE* f = std::fopen((dir + "/memory.stat").c_str(), "r")) {
                char key[64];
                unsigned long long v = 0;
                while (std::fscanf(f, "%63s %llu", key, &v) == 2)
                    if (std::strcmp(key, "file") == 0) {
                        file = v;
                        break;
                    }
                std::fclose(f);
            }
            const unsigned long long held = cur > file ? cur - file : 0;
            room = std::min(room, max > held ? (size_t) (max - held) : 0);
        }
        if (path == "/") break;
        const size_t cut = path.find_last_of('/');
        path = cut == 0 ? "/" : path.substr(0, cut);
    }
    return room;
}
#endif

// The RAM the machine has free for the model's file, or 0 when it cannot tell: under a cgroup's limit, what that
// leaves if it is less.
size_t ram_available() {
#if defined(STRATA_GPU_METAL)
    return strata::core::available_host_bytes().value_or(0);
#elif defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    size_t kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[128];
        while (std::fgets(line, sizeof(line), f))
            if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
        std::fclose(f);
    }
#ifdef __linux__
    return std::min(kb << 10, cgroup_room());
#else
    return kb << 10;
#endif
#endif
}

}  // namespace

// One expert on its way into the cache.  The engine's thread asks, the follower copies and sends, and the engine's
// thread gives it the slot once the upload has arrived.
struct Engine::Swap {
    enum { kFree, kAsked, kSent };
    std::atomic<int> at{kFree};
    int il = 0, e = 0;
    uint8_t* slot = nullptr;       // where it goes in VRAM: the slot of the expert it replaces
    bool adds = false;             // the slot was empty (grow_cache()): the cache holds one more
    cudaEvent_t done = nullptr;    // marks its upload
    int32_t from = -1;             // the pool_ slot it is copied from, held (pool_pin_) until it has arrived
    bool mapped = true;            // else read from the files
    int64_t takes = -1;            // the expert (layer * n_expert + expert) given its place in kept_, or -1
    int64_t gets = -1;             // the expert given `from` once it has arrived, or -1
};

void Engine::map_wait_idle() {
    if (!mapper_pause_on_ || map_pause_.load(std::memory_order_acquire) == 0) return;
    std::unique_lock<std::mutex> l(map_m_);
    for (;;) {
        map_cv_.wait(l, [&] {
            return map_quit_.load(std::memory_order_acquire) || map_pause_.load(std::memory_order_acquire) == 0;
        });
        if (map_quit_.load(std::memory_order_acquire)) return;
        map_cv_.wait_for(l, std::chrono::milliseconds(20), [&] {
            return map_quit_.load(std::memory_order_acquire) || map_pause_.load(std::memory_order_acquire) > 0;
        });
        if (map_quit_.load(std::memory_order_acquire)) return;
        if (map_pause_.load(std::memory_order_acquire) == 0) return;
    }
}

Engine::Engine() = default;

struct Engine::PreStage {
    std::mutex m;
    std::condition_variable cv;
    std::function<void()> fn;
    std::exception_ptr err;
    bool busy = false, quit = false;
    std::thread th;

    PreStage() {
        th = std::thread([this] {
            std::unique_lock<std::mutex> l(m);
            for (;;) {
                cv.wait(l, [&] { return busy || quit; });
                if (quit && !busy) break;
                auto work = std::move(fn);
                l.unlock();
                std::exception_ptr ep;
                try {
                    work();
                } catch (...) {
                    ep = std::current_exception();
                }
                l.lock();
                err = ep;
                busy = false;
                cv.notify_all();
            }
        });
    }
    ~PreStage() {
        {
            std::lock_guard<std::mutex> l(m);
            quit = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
    void go(std::function<void()> work) {
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [&] { return !busy; });
        fn = std::move(work);
        err = nullptr;
        busy = true;
        cv.notify_one();
    }
    void wait() {
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [&] { return !busy; });
        if (err) std::rethrow_exception(std::exchange(err, nullptr));
    }
};

Engine::~Engine() {
    pre_stage_.reset();
    next_.reset();
    OnCard here(device_, split_);
    {
        std::lock_guard<std::mutex> l(map_m_);
        map_quit_.store(true, std::memory_order_release);
    }
    map_cv_.notify_all();
    if (mapper_.joinable()) mapper_.join();
    {
        std::lock_guard<std::mutex> l(pool_m_);
        pool_quit_ = true;
    }
    pool_cv_.notify_all();
    for (std::thread& t : pool_threads_) t.join();
    if (follower_.joinable()) {
        {
            std::lock_guard<std::mutex> l(swap_m_);
            swap_quit_ = true;
        }
        swap_cv_.notify_all();
        follower_.join();
    }
    if (swap_st_) cudaStreamSynchronize(cs(swap_st_));
    if (up_) cudaStreamSynchronize(cs(up_));
    if (rs_) cudaStreamSynchronize(cs(rs_));
    if (st_) cudaStreamSynchronize(cs(st_));
    workers_.reset();
    mmq_.reset();
#if defined(STRATA_GPU_METAL)
    // Metal recordings retain their resources. Retire them before releasing the allocation owners.
    for (void* g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t) g);
    graphs_.clear();
#endif
    for (void* p : dev_allocs_) cudaFree(p);
    for (Kv& k : kv_) vmm_free(k);
    for (Seq& q : seqs_) {
        for (Kv& k : q.kv) vmm_free(k);
        // The fp16 twins of the int8 caches (Gemma 4's --kv int8) are the sequences'.
        if (q.twin_k.base) vmm_free(q.twin_k);
        if (q.twin_v.base) vmm_free(q.twin_v);
    }
    vmm_free(arena_);
    vmm_free(stage_map_);
    for (unsigned long long h : vpool_) cuMemRelease(h);   // the pool goes back to the card with the engine
    vpool_.clear();
    for (void* p : host_allocs_) cudaFreeHost(p);
    for (void* e : {ev_stage_[0], ev_stage_[1], ev_pp_up_[0], ev_pp_up_[1], ev_pp_st_[0], ev_pp_st_[1],
                    ev_ahead_, ev_free_, ev_in_[0], ev_in_[1], ev_out_[0], ev_out_[1], ev_hr_})
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : swap_pin_ev_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : ev_row_)
        if (e) cudaEventDestroy((cudaEvent_t) e);
    for (int j = 0; j < n_swap_; ++j)
        if (swap_[(size_t) j].done) cudaEventDestroy(swap_[(size_t) j].done);
    for (void* g : graphs_) cudaGraphExecDestroy((cudaGraphExec_t) g);
    blas_destroy(blas_);
    if (swap_st_) cudaStreamDestroy(cs(swap_st_));
    if (up_) cudaStreamDestroy(cs(up_));
    if (rs_) cudaStreamDestroy(cs(rs_));
    if (st_) cudaStreamDestroy(cs(st_));
}

void* Engine::dmalloc(size_t bytes, const char* what) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, std::max<size_t>(bytes, 256));
    if (e != cudaSuccess) {
        cudaGetLastError();   // as ck() does
        throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(bytes >> 20) +
                                 " MiB): " + cudaGetErrorString(e));
    }
    dev_allocs_.push_back(p);
    return p;
}

void* Engine::hmalloc(size_t bytes, const char* what) {
    void* p = nullptr;
    const std::string why = std::string(what) + " (" + std::to_string(bytes) + " bytes)";
    // A container at its memory limit refused pinned memory with "invalid argument" five times in five minutes
    // while a download filled its page cache; a moment later the kernel has reclaimed some.
    cudaError_t e = cudaSuccess;
    for (int tries = 0; tries < 4; ++tries) {
        e = cudaMallocHost(&p, std::max<size_t>(bytes, 256));
        if (e == cudaSuccess) break;
        cudaGetLastError();
        std::fprintf(stderr, "strata-poly: %s: %s, trying again\n", why.c_str(), cudaGetErrorString(e));
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    ck(e, why.c_str());
    host_allocs_.push_back(p);
    return p;
}

// What hmalloc() gave, given back.  Null is nothing.
void Engine::hfree(void* p) {
    if (!p) return;
    host_allocs_.erase(std::find(host_allocs_.begin(), host_allocs_.end(), p));
    ck(cudaFreeHost(p), "freeing pinned memory");
}

// A write into VRAM and a run of zeros in it, both on st_.
//
// They used to be plain cudaMemcpy()/cudaMemset(), which run on the implicit (legacy) stream.  That stream is
// NOT ordered against this engine's - every one of them is created with cudaStreamNonBlocking - so none of the
// cudaStreamSynchronize(cs(st_)) that guard VRAM waits for those copies.  The load fills the expert cache with
// them, and the first request whose prompt is longer than kKvGrow reaches cover() with rows to map: cover()
// asks shrink_cache() for the VRAM, and shrink_cache() gives pieces back (vmm_unmap, "the card must be done
// with them") while the load's last copies are still writing them.  The card then says
// "rms_norm: an illegal memory access" at the first token of the prompt - for any prompt over kKvGrow tokens, on
// any architecture (LFM2.5 and Qwen3.6 alike), and never for a shorter one, whose cover() has nothing to map
// and so never gives VRAM back.  On st_ the same copies are behind the syncs that were already there.
void Engine::h2d(void* dst, const void* src, size_t bytes) {
    ck(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs(st_)), "a copy into VRAM");
}

void Engine::zero_vram(void* dst, size_t bytes) {
    ck(cudaMemsetAsync(dst, 0, bytes, cs(st_)), "zeroing VRAM");
}

// A container whose memory is not much more than the model's files.  The file cache cannot hold them beside
// the engine, so an answer reads experts from the disk: on a pod with 80 GiB and two RTX 3080s, GLM REAP50's
// 79 GB file wrote at 6 tokens/s where 20.  And the pod ended the engine with SIGKILL in half of its long reads,
// within 2% of the limit, with no OOM kill counted by the kernel.  Said once at load; the remedy is RAM.
void Engine::mind_memory() {
#ifdef __linux__
    if (split_ && lo_ > 0) return;   // the first card's engine says it for all of them
    static const char* const files[] = {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"};
    unsigned long long limit = 0;
    for (const char* path : files) {
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        if (std::fscanf(f, "%llu", &limit) != 1) limit = 0;   // "max" when there is none
        std::fclose(f);
        break;
    }
    if (limit == 0 || limit >= (1ULL << 50)) return;   // none, or one beyond any machine's RAM
    const uint64_t file = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    if (file + (8ULL << 30) <= limit) return;   // the engine and the rest of the container take a few GiB
    std::fprintf(stderr, "strata-poly: the model's files are %.1f GiB and the container has %.1f GiB: the file "
                         "cache cannot hold them beside the engine, so answers will read experts from the disk, "
                         "and the container may end the engine\n",
                 (double) file / (1 << 30), (double) limit / (1 << 30));
#endif
}

void Engine::vmm_reserve(Mapped& m, size_t bytes) {
    CUdeviceptr p = 0;
    m.reserved = up_to(std::max<size_t>(bytes, 1), pool_on_ ? pg_ : grain_);   // a whole number of pool handles
    cu_ck(cuMemAddressReserve(&p, m.reserved, 0, 0, 0), "reserving addresses for VRAM");
    m.base = p;
}

// The pool: `bytes` of VRAM as handles of pg_ bytes, kept until the engine ends.  Creating a handle takes its VRAM
// (measured on Windows HIP: the card's free figure drops at the create, before anything is mapped), so what is
// claimed here is the engine's from now on.  The card may have less: the pool is what it could give.
void Engine::vpool_claim(size_t bytes) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    vpool_.reserve(vpool_.size() + bytes / pg_ + 1);
    for (size_t got = 0; got + pg_ <= bytes; got += pg_) {
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, pg_, &prop, 0) != CUDA_SUCCESS) {
            (void) cudaGetLastError();
            break;
        }
        vpool_.push_back(h);
    }
}

// The pool sized by what the OS lets this process have, where the OS says (Windows: the video memory budget).  The
// budget is not a constant: it fell from 7,383 to 6,975 MiB on an 8 GB card while this engine claimed 3.6 GiB, and a
// process that is over it has memory moved out to system RAM (150 MiB over: 2.4 GB moved, decode at 6 tokens/s).  So
// handles are created a step at a time and the budget and the usage are read again before each step, until what is
// left under the budget is `margin`: the room for what the engine allocates after the pool (recorded launches, library
// work space) and the desktop's growth.  False when there is no budget to read (elsewhere than Windows): the caller
// sizes the pool from the card's free VRAM.
bool Engine::vpool_claim_to_budget(size_t margin, size_t limit, size_t& claimed) {
    claimed = 0;
    cudaDeviceProp p{};
    uint64_t budget = 0, usage = 0;
    std::string why;
    if (cudaGetDeviceProperties(&p, device_) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!strata::platform::gpu_local_memory_budget(p.luid, budget, usage, why)) return false;
    const size_t step = size_t(256) << 20;
    for (;;) {
        if (!strata::platform::gpu_local_memory_budget(p.luid, budget, usage, why)) break;
        const uint64_t keep = (uint64_t) margin + pg_;
        if (budget <= usage + keep || vpool_bytes() + pg_ > limit) break;   // at the budget, or all the model can use
        const size_t room = std::min<uint64_t>({budget - usage - margin, step, limit - vpool_bytes()});
        const size_t before = vpool_.size();
        vpool_claim(room);
        claimed += (vpool_.size() - before) * pg_;
        if (vpool_.size() - before < room / pg_) break;   // the card had no more
    }
    return true;
}

// What the attention caches take for one step of their growth (cover() maps kKvGrow rows at a time, in handles of the
// pool's size): the room the pool keeps for the next one.
size_t Engine::kv_step_bytes() const {
    size_t b = 0;
    for (const Kv& k : kv_) b += up_to((size_t) ((kKvGrow + k.per - 1) / k.per) * k.bytes, pg_);
    return b;
}

// VRAM for the first `bytes` of m, in pieces of at most `piece` bytes.  Throws std::runtime_error.
void Engine::vmm_map(Mapped& m, size_t bytes, size_t piece, const char* what) {
    // With the pool a piece is one of its handles and comes from it, never from the card; a map it cannot serve
    // throws as a card that has no more VRAM does
    if (pool_on_) piece = pg_;
    bytes = std::min(up_to(bytes, pool_on_ ? pg_ : grain_), m.reserved);
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    piece = std::max(grain_, piece / grain_ * grain_);
    while (m.mapped < bytes) {
        const size_t n = std::min(bytes - m.mapped, piece);
        CUmemGenericAllocationHandle h = 0;
        // A handle of the pool when it has one.  Before fill_expert_cache() claims the pool, or in a model that has no
        // expert cache to claim it, a map with the pool empty still creates its handle, of the pool's size, and the
        // handle joins the pool when it is unmapped; once the pool is claimed an empty one means the card has no more.
        if (pool_on_ && !vpool_.empty()) {
            h = vpool_.back();
            vpool_.pop_back();
        } else if (pool_on_ && pool_claimed_) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        } else if (cuMemCreate(&h, n, &prop, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        const CUdeviceptr at = m.base + m.mapped;
        const CUresult mapped = cuMemMap(at, n, 0, h, 0);
        if (mapped != CUDA_SUCCESS) {
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
        }
        cu_ck(mapped, "mapping VRAM");
        m.pieces.emplace_back(h, n);
        m.mapped += n;
        const CUresult acc = cuMemSetAccess(at, n, &access, 1);
        if (acc != CUDA_SUCCESS) {   // HIP hands out the physical pages here, not at create: the card may not have
            cuMemUnmap(at, n);       // them even though the addresses do.  Leave m as it was and say no.
            if (pool_on_) vpool_.push_back(h);
            else cuMemRelease(h);
            m.pieces.pop_back();
            m.mapped -= n;
            (void) cudaGetLastError();   // HIP's failed SetAccess leaves a sticky error: do not let it escape with the throw
            throw std::runtime_error("no VRAM for " + std::string(what) + " (" + std::to_string(n >> 20) +
                                     " MiB more)");
        }
        // A handle the pool kept holds what its last map left in it, expert bytes or old rows, where a created one
        // comes zeroed from the system.  Rows nothing has written yet are read by the kernels' tiles (the causal mask
        // does not stop a NaN from them), so a piece is zeroed as it is mapped.  Not the staging buffer: its uploads
        // run on another stream, and everything it holds is written before it is read.
        if (pool_on_ && &m != &stage_map_) zero_vram((void*) at, n);
    }
}

// Gives back the pieces of m that lie past its first `bytes`.  The card must be done with them.
void Engine::vmm_unmap(Mapped& m, size_t bytes) {
    const size_t had = m.mapped;
    while (!m.pieces.empty() && m.mapped - m.pieces.back().second >= bytes) {
        const auto [h, n] = m.pieces.back();
        m.mapped -= n;
        m.pieces.pop_back();
        cu_ck(cuMemUnmap(m.base + m.mapped, n), "unmapping VRAM");
        if (pool_on_) vpool_.push_back(h);   // kept: the next map of any region takes it
        else cu_ck(cuMemRelease(h), "unmapping VRAM");
    }
    if (pool_on_) return;   // nothing went back to the card, so there are no addresses to free for it either
#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
    // On ROCm the released pieces stay the process's while their addresses are reserved (an RX 9070 XT: 320 MiB
    // unmapped and released, 32 MiB more free; the addresses freed, all of it).  The kept pieces leave their
    // addresses, which are freed and reserved again where they were, and come back with their bytes.  Once the first
    // has left, the slots, the recorded launches and m point at VRAM that is not there: a step that fails from
    // there on ends the engine (the server starts it again for the next request) rather than reading that VRAM.
    if (m.mapped == had || !m.base) return;
    const auto must = [](CUresult r, const char* what) {
        if (r == CUDA_SUCCESS) return;
        const char* s = nullptr;
        (void) cuGetErrorString(r, &s);
        std::fprintf(stderr, "strata-poly: %s while giving VRAM back: %s; the caches are no longer mapped, so the "
                             "engine stops\n", what, s ? s : "unknown error");
        std::abort();
    };
    for (size_t at = m.mapped, i = m.pieces.size(); i > 0; --i) {
        at -= m.pieces[i - 1].second;
        must(cuMemUnmap(m.base + at, m.pieces[i - 1].second), "unmapping the kept VRAM");
    }
    size_t free_b = 0, total_b = 0;
    (void) cudaMemGetInfo(&free_b, &total_b);
    const CUdeviceptr was = m.base;
    must(cuMemAddressFree(m.base, m.reserved), "freeing the addresses");
    CUdeviceptr p = 0;
    must(cuMemAddressReserve(&p, m.reserved, 0, was, 0), "reserving the addresses again");
    if (p != was) {   // the slots and the recorded launches point into the old addresses
        std::fprintf(stderr, "strata-poly: the VRAM addresses could not be reserved again where they were, so the "
                             "engine stops\n");
        std::abort();
    }
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = device_;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t at = 0;
    for (const auto& [h, n] : m.pieces) {
        must(cuMemMap(m.base + at, n, 0, h, 0), "mapping VRAM again");
        must(cuMemSetAccess(m.base + at, n, &access, 1), "mapping VRAM again");
        at += n;
    }
    // amdgpu counts the VRAM as free 2 to 5 ms later: a reading before that (mind_vram()'s log line, cover()) is
    // short by what was given back.  At most 100 ms, as another program may take VRAM meanwhile.
    const size_t back = (had - m.mapped) / 8 * 7, want = free_b + back;
    for (int i = 0; i < 100 && free_b < want; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        (void) cudaMemGetInfo(&free_b, &total_b);
    }
#else
    (void) had;
#endif
}

// For the destructor: what is left of m, and its addresses, without throwing.
void Engine::vmm_free(Mapped& m) {
    for (; !m.pieces.empty(); m.pieces.pop_back()) {
        m.mapped -= m.pieces.back().second;
        cuMemUnmap(m.base + m.mapped, m.pieces.back().second);
        cuMemRelease(m.pieces.back().first);
    }
    if (m.base) cuMemAddressFree(m.base, m.reserved);
    m.base = 0;
}

#if defined(STRATA_GPU_METAL)
namespace {
constexpr size_t kMetalHostReserve = size_t(4) << 30;
constexpr size_t kMetalGrowthMargin = size_t(512) << 20;
constexpr size_t kMetalRefillCushion = size_t(256) << 20;
}

std::optional<uint64_t> Engine::metal_host_available() const {
    return strata::core::available_host_bytes();
}

size_t Engine::metal_host_headroom() {
    const auto memory = metal_host_available();
    if (memory) return *memory > kMetalHostReserve ? size_t(*memory - kMetalHostReserve) : 0;
    if (!metal_host_warning_) {
        std::fprintf(stderr, "strata-poly: host memory is unavailable; balanced Metal uses the Metal budget only\n");
        metal_host_warning_ = true;
    }
    return SIZE_MAX;
}

void Engine::metal_sync_memory() {
    settle_swaps();
    for (void* s : {st_, up_, rs_, swap_st_})
        if (s) ck(cudaStreamSynchronize(cs(s)), "moving Metal allocations");
}

void Engine::metal_invalidate_graphs() {
    // Graphs own resources as well as raw argument pointers. Clear every sequence's recordings before
    // retiring an allocation; otherwise a parked sequence can replay old pointers or keep that memory alive.
    for (void* g : graphs_) ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "invalidating Metal graphs");
    graphs_.clear();
    for (Layer& l : layers_) {
        l.pre_route.clear(); l.heads.clear(); l.shared.clear(); l.tail.clear(); l.card_moe.clear(); l.rows_heads.clear();
        l.card = -1;
    }
    passes_.clear();
    tail_ = nullptr;
    for (Seq& q : seqs_) {
        q.heads.clear(); q.tails.clear(); q.passes.clear(); q.tail = nullptr;
    }
    recorded_ = false;
    // Force the next GPU-routed call to upload fresh expert addresses, including indirect dependencies.
    h_slots_.clear();
    if (d_slots_) {
        const void* empty = nullptr;
        ck(gpu::metal::register_indirect(d_slots_, &empty, 0), "clearing expert dependencies");
    }
}

void Engine::metal_resize_cache(size_t limit) {
    if (freeze_experts_) throw std::runtime_error("balanced Metal cannot resize a frozen expert cache");
    const size_t previous_limit = metal_cache_limit_;
    const int previous_reserve = opt_.vram_reserve_mib;
    metal_cache_limit_ = limit;
    try {
        resize_card_cache(previous_reserve);
    } catch (...) {
        metal_cache_limit_ = previous_limit;
        opt_.vram_reserve_mib = previous_reserve;
        throw;
    }
    metal_cache_limit_ = previous_limit;
    opt_.vram_reserve_mib = previous_reserve;
}

bool Engine::metal_mind_memory() {
    if (!opt_.gpu_experts || n_moe_ == 0 || freeze_experts_) return false;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "balanced Metal budget");
    const size_t reserve = size_t(std::max(reserve_mib_, 256)) << 20;
    const size_t held = metal_cache_bytes_;
    const size_t available = free_b > SIZE_MAX - held ? SIZE_MAX : free_b + held;
    size_t target = available > reserve ? available - reserve : 0;
    const auto host = metal_host_available();
    if (host) {
        const size_t host_total = *host > SIZE_MAX - held ? SIZE_MAX : size_t(*host) + held;
        target = std::min(target, host_total > kMetalHostReserve ? host_total - kMetalHostReserve : 0);
    } else {
        (void) metal_host_headroom(); // issue the one-time fallback diagnostic
    }
    if (target < held) {
        metal_growth_samples_ = 0;
        metal_resize_cache(target);
        return metal_cache_bytes_ != held;
    }
    // A refill leaves its own cushion. Require a useful net increase before rereading the whole cache.
    if (all_cached() || target - held < kMetalGrowthMargin + kMetalRefillCushion ||
        (host && *host < kMetalHostReserve + kMetalGrowthMargin)) {
        metal_growth_samples_ = 0;
        return false;
    }
    if (++metal_growth_samples_ < 2) return false;
    metal_growth_samples_ = 0;
    metal_resize_cache(target);
    return metal_cache_bytes_ != held;
}

void Engine::metal_cover(int64_t end) {
    if (end < 0 || end > opt_.max_context) throw std::runtime_error("the context is full");
    if (end <= kv_rows_) { kv_reach_ = std::max(kv_reach_, end); return; }
    const int64_t rows = kv_rows_for(end);
    struct Replacement { size_t index, capacity; void* p; };
    std::vector<Replacement> next;
    size_t peak = 0;
    for (size_t i = 0; i < bufs_.size(); ++i) {
        const Buf& b = bufs_[i];
        if (!b.per) continue;
        const size_t capacity = size_t((rows + b.per - 1) / b.per) * b.bytes;
        if (capacity <= b.capacity) continue;
        if (capacity > SIZE_MAX - peak) throw std::runtime_error("Metal attention cache size overflow");
        peak += capacity; // old buffers stay alive until every replacement has been copied and rebound
        next.push_back({i, capacity, nullptr});
    }
    if (next.empty()) { kv_rows_ = rows; kv_reach_ = std::max(kv_reach_, end); return; }
    metal_sync_memory();
    const auto headroom = [&] {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "growing Metal attention cache");
        const size_t reserve = size_t(std::max(reserve_mib_, 256)) << 20;
        return std::min(free_b > reserve ? free_b - reserve : 0, metal_host_headroom());
    };
    size_t room = headroom();
    bool reduced = false;
    if (room < peak && exp_) {
        if (freeze_experts_)
            throw std::runtime_error("balanced Metal KV growth needs memory held by frozen experts; reduce context or unfreeze the cache");
        const size_t cut = peak - room;
        metal_resize_cache(metal_cache_bytes_ > cut ? metal_cache_bytes_ - cut : 0);
        reduced = true;
        room = headroom();
    }
    if (room < peak)
        throw std::runtime_error("not enough unified memory to grow the Metal attention cache; existing rows are preserved");
    const auto release = [&](void* p) {
        if (!p) return;
        const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), p);
        if (it != dev_allocs_.end()) dev_allocs_.erase(it);
        ck(cudaFree(p), "retiring a Metal attention cache");
    };
    const std::vector<Buf> old = bufs_;
    try {
        for (Replacement& r : next) {
            r.p = dmalloc(r.capacity, "growing the attention cache");
            // Preserve the entire old capacity: speculative draft rows can extend beyond pos_.
            ck(cudaMemcpyAsync(r.p, old[r.index].p, old[r.index].capacity, cudaMemcpyDeviceToDevice, cs(st_)),
               "copying the attention cache");
        }
        ck(cudaStreamSynchronize(cs(st_)), "copying the attention cache");
        metal_invalidate_graphs();
        for (const Replacement& r : next) { bufs_[r.index].p = r.p; bufs_[r.index].capacity = r.capacity; }
        again_ = 0;
        alloc_caches();
        again_ = SIZE_MAX;
    } catch (...) {
        // Rebind the old addresses before freeing replacements, including on an architecture rebind failure.
        bufs_ = old;
        again_ = 0;
        try { alloc_caches(); } catch (...) { again_ = SIZE_MAX; std::terminate(); }
        again_ = SIZE_MAX;
        (void) cudaStreamSynchronize(cs(st_));
        for (const Replacement& r : next) release(r.p);
        throw;
    }
    for (const Replacement& r : next) release(old[r.index].p);
    kv_rows_ = rows;
    kv_reach_ = std::max(kv_reach_, end);
    if (reduced && !freeze_experts_) {
        // Refill only after the old KV buffers have gone; failure must not invalidate committed rows.
        try { metal_resize_cache(SIZE_MAX); }
        catch (const std::exception& e) { std::fprintf(stderr, "strata-poly: Metal expert cache remains reduced: %s\n", e.what()); }
    }
}
#endif

void* Engine::kv_alloc(size_t bytes, int per) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    const size_t all = (size_t) ((opt_.max_context + per - 1) / per) * bytes;
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        const size_t capacity = (size_t) ((kv_rows_for(1) + per - 1) / per) * bytes;
        void* p = dmalloc(capacity, "the initial attention cache");
        bufs_.push_back({p, bytes, per, capacity});
        return p;
    }
#endif
    void* p = nullptr;
    if (!vmm_ || !opt_.kv_grow) {
        p = dmalloc(all, "the attention cache");
    } else {
        Kv k;
        k.bytes = bytes;
        k.per = per;
        vmm_reserve(k, all);
        kv_.push_back(std::move(k));
        p = (void*) kv_.back().base;
    }
    bufs_.push_back({p, bytes, per});
#if defined(STRATA_GPU_METAL)
    bufs_.back().capacity = all;
#endif
    return p;
}

void* Engine::seq_alloc(size_t bytes, const char* what) {
    if (again_ != SIZE_MAX) return bufs_.at(again_++).p;
    void* p = dmalloc(bytes, what);
    bufs_.push_back({p, bytes, 0});
#if defined(STRATA_GPU_METAL)
    bufs_.back().capacity = bytes;
#endif
    return p;
}

// The bound sequence's members to its place in seqs_, and the layers' launches recorded with its buffers.
void Engine::park_bound() {
    Seq& q = seqs_[(size_t) bound_];
    q.pos = pos_;
    q.kv_rows = kv_rows_;
    q.kv_reach = kv_reach_;
    q.ahead_pos = ahead_pos_;
    q.ahead_tok = ahead_tok_;
    q.state = state_;
    q.kv = std::exchange(kv_, {});
    q.bufs = std::exchange(bufs_, {});
    q.images = std::exchange(images_, {});
    q.heads.resize(layers_.size());
    for (size_t il = 0; il < layers_.size(); ++il) q.heads[il] = std::exchange(layers_[il].heads, {});
    if (!batch_tails()) {
        q.tails.resize(layers_.size());
        for (size_t il = 0; il < layers_.size(); ++il) q.tails[il] = std::exchange(layers_[il].tail, {});
    }
    q.passes = std::exchange(passes_, {});
    q.tail = std::exchange(tail_, nullptr);
    q.wtail = std::exchange(wtail_, {});
    // The fp16 twin of the int8 caches is the sequence's too (Gemma 4's --kv int8).
    q.twin_k = std::exchange(twin_k_, {});
    q.twin_v = std::exchange(twin_v_, {});
    q.twin_mapped = std::exchange(twin_mapped_, 0);
}

// Sequence s's members in place of the ones park_bound() put away, and the architecture's pointers into its
// buffers: alloc_caches() again, handed the buffers it was given for s in the order it asked for them.
void Engine::take_bound(int s) {
    Seq& q = seqs_[(size_t) s];
    pos_ = q.pos;
    kv_rows_ = q.kv_rows;
    kv_reach_ = q.kv_reach;
    ahead_pos_ = q.ahead_pos;
    ahead_tok_ = q.ahead_tok;
    state_ = q.state;
    if (draft_) hn_ = state_ + rec_n_;
    kv_ = std::exchange(q.kv, {});
    bufs_ = std::exchange(q.bufs, {});
    images_ = std::exchange(q.images, {});
    ++images_set_;
    for (size_t il = 0; il < layers_.size() && il < q.heads.size(); ++il) layers_[il].heads = std::exchange(q.heads[il], {});
    if (!batch_tails()) {
        for (size_t il = 0; il < layers_.size(); ++il)
            layers_[il].tail = il < q.tails.size() ? std::exchange(q.tails[il], {}) : std::vector<void*>{};
    }
    passes_ = std::exchange(q.passes, {});
    tail_ = std::exchange(q.tail, nullptr);
    wtail_ = std::exchange(q.wtail, {});
    // The fp16 twin of the int8 caches (Gemma 4's --kv int8) comes back with the sequence it belongs to.
    twin_k_ = std::exchange(q.twin_k, {});
    twin_v_ = std::exchange(q.twin_v, {});
    twin_mapped_ = std::exchange(q.twin_mapped, 0);
    bound_ = s;
    again_ = 0;
    alloc_caches();
    again_ = SIZE_MAX;
}

void Engine::hold(int s) {
    if (s == bound_) return;
    park_bound();
    take_bound(s);
}

void Engine::bind(int s) {
    if (s < 0 || s >= (int) seqs_.size()) throw std::logic_error("bind: no such sequence");
    if (win_ > 0) throw std::logic_error("bind: a window's tokens are not kept yet");
    hold(s);
    if (next_) next_->bind(s);
}

// The buffers of the two sequences were asked for in the same order with the same sizes.  Of a growing one the rows
// before the position are copied, of another one all of it.
void Engine::copy_seq(int from, int to) {
    if (from < 0 || from >= sequences() || to < 0 || to >= sequences()) throw std::logic_error("copy_seq: no such sequence");
    if (win_ > 0) throw std::logic_error("copy_seq: a window's tokens are not kept yet");
    if (from != to) {
        OnCard here(device_, split_);
        const int home = bound_;
        hold(from);
        const int64_t pos = pos_;
        const std::vector<Buf> src = bufs_;
        const float* state = state_;
        const std::vector<Image> images = images_;
        hold(to);
        if (pos > 0) cover(pos);
        for (size_t i = 0; i < bufs_.size(); ++i) {
            const Buf& b = src[i];
            const size_t bytes = b.per ? (size_t) ((pos + b.per - 1) / b.per) * b.bytes : b.bytes;
            if (bytes) ck(cudaMemcpyAsync(bufs_[i].p, b.p, bytes, cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        }
        ck(cudaMemcpyAsync(state_, state, state_n_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "copy_seq");
        ck(cudaStreamSynchronize(cs(st_)), "copy_seq");
        pos_ = pos;
        images_ = images;
        ++images_set_;
        ahead_pos_ = -1;
        hold(home);
    }
    if (next_) next_->copy_seq(from, to);
}

// The attention caches' VRAM for the rows below `end`: rows kKvGrow at a time, kKvAhead more for the answer to go
// on.  The expert cache gives it up (shrink_cache()), as if the rows had been there when it was filled: the
// reserve stays for what is recorded later.  A quarter of the reserve stays free whatever else took VRAM since
// (mind_vram()).
void Engine::cover(int64_t end) {
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && opt_.kv_grow) {
        metal_cover(end);
        return;
    }
#endif
    kv_reach_ = std::max(kv_reach_, end);
    if (kv_.empty() || end <= kv_rows_) return;
    const int64_t rows = kv_rows_for(end);
    const auto size = [rows](const Kv& k) { return (size_t) ((rows + k.per - 1) / k.per) * k.bytes; };
    size_t more = 0, held = arena_.mapped + other_rows();
    for (const Kv& k : kv_) {
        const size_t want = std::min(up_to(size(k), pool_on_ ? pg_ : grain_), k.reserved);
        if (want > k.mapped) more += want - k.mapped;   // trim_card_kv() leaves a piece it cuts through
        held += k.mapped;
    }
    if (exp_ && pool_on_) {
        // What the rows need beyond what the pool holds comes out of the expert cache, which gives its pieces to the
        // pool (shrink_cache()); nothing is asked of the card.  With the cache gone and the pool still short, the
        // maps below throw: the context does not fit the VRAM this engine has.
        if (more > vpool_bytes()) shrink_cache(more - vpool_bytes());
    } else if (exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const size_t quarter = (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
        size_t cut = held + more > budget_ ? held + more - budget_ : 0;
        if (free_b < more + quarter) cut = std::max(cut, more + quarter - free_b);
        if (cut) shrink_cache(cut);
    }
    // in pieces of kKvGrow rows, so that trim_card_kv() can give back what a long read mapped in one go
    for (Kv& k : kv_)
        vmm_map(k, size(k), (size_t) ((kKvGrow + k.per - 1) / k.per) * k.bytes, "the attention cache");
    kv_rows_ = rows;
}

int64_t Engine::kv_rows_for(int64_t end) const {
    return std::min<int64_t>(opt_.max_context, (end + kKvAhead + kKvGrow - 1) / kKvGrow * kKvGrow);
}

size_t Engine::trim_kv(int64_t end) {
    size_t freed = 0;
    for (Engine* e = this; e; e = e->next_.get()) freed += e->trim_card_kv(end);
    return freed;
}

// A card that holds every expert keeps the whole context's rows (load()): nothing would take what they give back.
size_t Engine::trim_card_kv(int64_t end) {
    const int64_t before = kv_reach_;
    kv_reach_ = end;
    if (kv_.empty() || !exp_ || all_cached()) return 0;
    const int64_t rows = kv_rows_for(std::max(end, before));
    if (rows >= kv_rows_) return 0;
    OnCard here(device_, split_);
    ck(cudaDeviceSynchronize(), "the attention cache");
    size_t freed = 0;
    for (Kv& k : kv_) {
        const size_t had = k.mapped;
        vmm_unmap(k, (size_t) ((rows + k.per - 1) / k.per) * k.bytes);
        freed += had - k.mapped;
    }
    kv_rows_ = rows;
    return freed;
}

// Every expert on its way into the cache arrives and takes its slot.
void Engine::settle_swaps() {
    if (n_swap_ == 0) return;
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)
        while (swap_[(size_t) j].at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
    ck(cudaStreamSynchronize(cs(swap_st_)), "expert upload");
    follow(0);
}

// The expert cache gives up `bytes` or a little more from its end, and loads nothing again: the experts whose
// slots lie there and that were used more than cached ones before the cut take those ones' slots, as follow()
// ranks them, and the others leave the cache.
void Engine::shrink_cache(size_t bytes) {
    // STRATA_FREEZE_EXPERTS: a frozen answer reads a cache that never changes.  shrink_cache() would move
    // experts between slots mid-answer (cover() calls it when the attention caches grow, and mind_vram() when
    // another program takes VRAM), which is exactly the change the freeze is there to keep out.  A frozen
    // answer's cache is the one its first token saw; the request after it may size it again.
    if (freeze_experts_) return;
    size_t cut = arena_.mapped;
    for (size_t i = arena_.pieces.size(); i > 0 && arena_.mapped - cut < bytes; --i) cut -= arena_.pieces[i - 1].second;
    settle_swaps();
    fill_now();
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    const size_t ne = (size_t) n_expert_, end = cut > kTail ? cut - kTail : 0;   // kTail stays past the last slot
    struct Held {
        float recent;
        int64_t prior;
        int il, e;
    };
    const auto held = [&](int il, int e) {
        const size_t i = (size_t) il * ne + (size_t) e;
        return Held{recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + use_[i], il, e};
    };
    const auto more = [](const Held& a, const Held& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior;
    };
    // Preserve whole-layer residency: never poke the first hole into a layer that is 100% cached and untouched by
    // the cut, so hybrid call-major runs and zero-staging layers survive KV cache growth.
    std::vector<uint8_t> full_keep(layers_.size(), 0);
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0 || L.slot.empty()) continue;
        bool all_ok = true;
        for (int e = 0; e < n_expert_; ++e) {
            const uint8_t* s = L.slot[(size_t) e];
            if (!s || (size_t) (s - exp_) + L.slot_bytes > end) {
                all_ok = false;
                break;
            }
        }
        full_keep[(size_t) il] = all_ok ? 1 : 0;
    }
    std::vector<Held> past;
    std::vector<std::vector<Held>> low((size_t) n_trade_);   // the cached ones before the cut, by slot size
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const uint8_t* s = L.slot[(size_t) e];
            if (!s) continue;
            if ((size_t) (s - exp_) + L.slot_bytes > end) past.push_back(held(il, e));
            else if (!full_keep[(size_t) il]) low[(size_t) L.trade].push_back(held(il, e));
        }
    }
    std::sort(past.begin(), past.end(), more);
    for (std::vector<Held>& l : low) std::sort(l.begin(), l.end(), [&](const Held& a, const Held& b) { return more(b, a); });
    std::vector<size_t> next((size_t) n_trade_, 0);
    for (const Held& x : past) {
        const Layer& L = layers_[(size_t) x.il];
        uint8_t*& from = layers_[(size_t) x.il].slot[(size_t) x.e];
        const std::vector<Held>& l = low[(size_t) L.trade];
        size_t& k = next[(size_t) L.trade];
        if (k < l.size() && more(x, l[k])) {
            uint8_t*& to = layers_[(size_t) l[k].il].slot[(size_t) l[k].e];
            ck(cudaMemcpyAsync(to, from, L.slot_bytes, cudaMemcpyDeviceToDevice, cs(st_)), "the expert cache");
            from = to;
            to = nullptr;
            ++k;
        } else {
            from = nullptr;
        }
        --cached_;
    }
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    vmm_unmap(arena_, cut);
    if (cut > kTail) zero_vram(exp_ + end, kTail);
    exp_at_ = std::min(exp_at_, end);
    staged_il_ = -1;
}

float* Engine::fbuf(size_t n) {
    float* p = scratch_ ? scratch_ + scratch_at_ : nullptr;
    scratch_at_ += (n + 63) & ~size_t(63);
    return p;
}

int64_t Engine::meta_u(const char* key, int64_t fallback) const {
    const MetaValue* v = gg_ ? gg_->get(key) : nullptr;
    return v && v->is_num() ? (int64_t) v->u : fallback;
}

// A layer's tensor, under any of its names.  The draft block's are in the file it comes from.
const TensorInfo* Engine::tensor(int il, const char* name) const {
    const Shards& g = block_ && il >= n_layer_ ? *block_ : *gg_;
    const int fl = file_layer(il);
    if (const TensorInfo* t = g.find(blk(fl, name))) return t;
    if (const Names* n = tensor_alias(name))
        for (const char* other : n->other)
            if (const TensorInfo* t = other ? g.find(blk(fl, other)) : nullptr) return t;
    return nullptr;
}

// A value of the metadata of the model that `g` is a file of, under any of the names converters give it.
const MetaValue* Engine::meta_in(const Shards& g, const char* key) const {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return nullptr;
    const std::string pre = arch->s + ".";
    if (const MetaValue* v = g.get(pre + key)) return v;
    if (const Names* n = meta_alias(key))
        for (const char* other : n->other)
            if (const MetaValue* v = other ? g.get(pre + other) : nullptr) return v;
    return nullptr;
}

int Engine::shape_i(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (int) v->u;
}

float Engine::shape_f(const char* key) const {
    const MetaValue* v = meta_in(*gg_, key);
    if (!v) throw std::runtime_error("the GGUF has no " + gg_->get("general.architecture")->s + "." + key);
    return (float) v->f;
}

// What every architecture's file says of the model: its layers, its width, its vocabulary and its experts.
//
// The block that guesses a second token after the model's own is one more block after the model's.  It is the
// model's and not a file's: a file that leaves it out can take it from another file of the model (draft_model).
// One converter gives the block a token table or an output matrix of its own, which this engine does not run.
void Engine::load_shape() {
    const MetaValue* nextn = meta_in(*gg_, "nextn_predict_layers");
    n_layer_ = shape_i("block_count") - (nextn ? (int) nextn->u : 0);
    if (opt_.draft && opt_.window != 1) {
        const std::string probe = blk(n_layer_, "nextn.eh_proj.weight");
        if (nextn && nextn->u == 1 && gg_->find(probe)) block_ = gg_.get();
        else if (dg_ && dg_->find(probe)) block_ = dg_.get();
        else if (dg_)
            throw std::runtime_error(opt_.draft_model + " has no block that guesses ahead for this model: no tensor " +
                                     probe);
    }
    draft_ = block_ && !tensor(n_layer_, "nextn.embed_tokens.weight") &&
             !tensor(n_layer_, "nextn.shared_head_head.weight");
    if (!draft_) block_ = nullptr;
    block_layer_ = draft_;
    n_embd_ = shape_i("embedding_length");
    // a file without the key has as many tokens as its token table
    const MetaValue* vocab = meta_in(*gg_, "vocab_size");
    const TensorInfo* te = gg_->find("token_embd.weight");
    n_vocab_ = vocab ? (int) vocab->u : te && te->shape.size() == 2 ? (int) te->shape[1] : 0;
    rms_eps_ = shape_f("attention.layer_norm_rms_epsilon");
    n_expert_ = shape_i("expert_count");
    n_used_ = shape_i("expert_used_count");
    const MetaValue* exp_ff = meta_in(*gg_, "expert_feed_forward_length");
    if (exp_ff && exp_ff->type == MetaType::ARRAY) {
        n_ff_exp_ = 0;
        for (const MetaValue& it : exp_ff->items)
            if (it.u > 0) {
                n_ff_exp_ = (int) it.u;
                break;
            }
    } else {
        n_ff_exp_ = shape_i("expert_feed_forward_length");
    }
    const MetaValue* shexp = meta_in(*gg_, "expert_shared_feed_forward_length");
    n_ff_shexp_ = shexp ? (int) shexp->u : n_ff_exp_;

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    need(n_layer_ > 0 && n_embd_ > 0 && n_embd_ % 32 == 0 && n_vocab_ > 0, "bad block_count or embedding_length");
    need(n_used_ >= 1 && n_used_ <= kMaxUsed && n_used_ <= n_expert_, "bad expert_used_count");

    // a block from another file must be this model's: a pruned model's has fewer experts to choose among
    if (block_ && block_ != gg_.get()) {
        const TensorInfo* gate = tensor(n_layer_, "ffn_gate_inp.weight");
        if (!gate || gate->shape.size() != 2 || (int64_t) gate->shape[0] != n_embd_ ||
            (int64_t) gate->shape[1] != n_expert_)
            throw std::runtime_error(opt_.draft_model + " is not a file of this model: its block's router is " +
                                     (gate ? shape_of(*gate) : std::string("missing")) + ", the model's layers have [" +
                                     std::to_string(n_embd_) + ", " + std::to_string(n_expert_) + "]");
    }
}

// A MoE layer: its router and shared expert to VRAM, and its routed experts' places in the file, where they
// stay; fill_expert_cache() copies the ones VRAM has room for.  A file may keep an expert's gate and up in one
// tensor, the gate's rows first.
void Engine::load_moe(int il, bool shared) {
    Layer& L = layers_[(size_t) il];
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };
    L.moe = true;
    L.gate_inp = mat("ffn_gate_inp.weight", n_embd_, n_expert_);
    if (shared) {
        L.sh_gate = mat("ffn_gate_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
        L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);
    }

    auto exps = [&](const char* n, int64_t n_in, int64_t rows) -> const TensorInfo& {
        const TensorInfo* t = tensor(il, n);
        if (!t) throw std::runtime_error("the GGUF has no tensor " + blk(il, n));
        if (t->shape.size() != 3 || (int64_t) t->shape[0] != n_in || (int64_t) t->shape[1] != rows ||
            (int64_t) t->shape[2] != n_expert_)
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                     std::to_string(rows) + ", " + std::to_string(n_expert_) + "]");
        return *t;
    };
    const int ed = moe_dim();
    const TensorInfo& td = exps("ffn_down_exps.weight", n_ff_exp_, ed);
    L.d_type = td.type;
    L.d_bytes = home(td).payload(td) / (size_t) n_expert_;
    L.exp_down = home(td).data(td);
    if (tensor(il, "ffn_gate_up_exps.weight")) {
        const TensorInfo& gu = exps("ffn_gate_up_exps.weight", ed, 2 * n_ff_exp_);
        L.gu_type = gu.type;
        L.gu_stride = home(gu).payload(gu) / (size_t) n_expert_;
        L.gu_bytes = L.gu_stride / 2;
        L.exp_gate = home(gu).data(gu);
        L.exp_up = L.exp_gate + L.gu_bytes;
        L.u_type = L.gu_type;
        L.u_bytes = L.gu_bytes;
        L.u_stride = L.gu_stride;
    } else if (no_gate_ && !tensor(il, "ffn_gate_exps.weight")) {
        const TensorInfo& tu = exps("ffn_up_exps.weight", ed, n_ff_exp_);
        L.no_gate = true;
        L.gu_type = tu.type;
        L.gu_stride = L.gu_bytes = home(tu).payload(tu) / (size_t) n_expert_;
        L.u_type = tu.type;
        L.u_stride = L.u_bytes = 0;
        L.exp_gate = home(tu).data(tu);
        L.exp_up = nullptr;
    } else {
        const TensorInfo& tg = exps("ffn_gate_exps.weight", ed, n_ff_exp_);
        const TensorInfo& tu = exps("ffn_up_exps.weight", ed, n_ff_exp_);
        L.gu_type = tg.type;
        L.gu_stride = L.gu_bytes = home(tg).payload(tg) / (size_t) n_expert_;
        L.u_type = tu.type;
        L.u_stride = L.u_bytes = home(tu).payload(tu) / (size_t) n_expert_;
        L.exp_gate = home(tg).data(tg);
        L.exp_up = home(tu).data(tu);
        // up starts gu_bytes into a slot, which keeps every slot's blocks at 8 bytes (see the slot sizes)
        if (L.mixed() && L.gu_bytes % 8 != 0)
            throw std::runtime_error(tg.name + " and " + tu.name + " have different types and the gate of an expert is "
                                     + std::to_string(L.gu_bytes) + " bytes, not a multiple of 8");
    }
    L.gu_step = L.gu2();
    if (L.mixed()) {   // Flint NanoPlus: 335,872 + 270,336 bytes, whole blocks of neither IQ2_S (82) nor IQ2_XXS (66)
        const size_t unit = std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type), ggml_type_size((ggml_type) L.u_type)),
                                     size_t(8));
        L.gu_step = (L.gu_step + unit - 1) / unit * unit;
    }
    std::string err;
    if (!cpu_expert_types_ok((int) L.gu_type, (int) L.d_type, ed, n_ff_exp_, err) ||
        (!L.no_gate && !cpu_expert_types_ok((int) L.u_type, (int) L.d_type, ed, n_ff_exp_, err)))
        throw std::runtime_error(blk(il, "ffn_*_exps.weight: ") + err);
    L.slot.assign((size_t) n_expert_, nullptr);
    ++n_moe_;
    if (owns_experts((size_t) il)) ++n_owned_moe_;
}

#if defined(STRATA_GPU_METAL)
constexpr bool kMetal = true;
#else
constexpr bool kMetal = false;
#endif

// --plan's view of a model's heads: the header values each engine's load_geometry reads (kv_rules.hpp, KvShape).
// lfm2moe's head is its width over its heads, and its key heads are a list a layer, 0 for a convolution layer's.
static KvShape plan_shape(const Shards& file, const std::string& name) {
    const auto get = [&](const char* key) { return file.get(name + "." + key); };
    const auto num = [&](const char* key) {
        const MetaValue* v = get(key);
        return v ? (int) v->u : 0;
    };
    KvShape s;
    s.kv_heads = num("attention.head_count_kv");
    // a list a layer (Inkling 2's): its first layer with attention
    if (const MetaValue* kv = get("attention.head_count_kv"); kv && kv->type == MetaType::ARRAY)
        for (const MetaValue& h : kv->items)
            if (h.u) {
                s.kv_heads = (int) h.u;
                break;
            }
    s.head = num("attention.key_length");
    s.head_swa = num("attention.key_length_swa");
    if (name == "lfm2moe") {
        const int heads = num("attention.head_count");
        s.head = heads > 0 ? num("embedding_length") / heads : 0;
        s.kv_heads = 0;
        if (const MetaValue* kv = get("attention.head_count_kv"); kv && kv->type == MetaType::ARRAY)
            for (const MetaValue& h : kv->items)
                if (h.u) {
                    s.kv_heads = (int) h.u;
                    break;
                }
    }
    return s;
}

// --plan: the model's header is mapped and read, nothing behind it, and no device is asked anything.
bool Engine::plan(const Options& o, std::vector<std::string>& lines, std::string& err) {
    try {
        const Shards file(o.model);
        const MetaValue* arch = file.get("general.architecture");
        if (!arch || arch->type != MetaType::STRING || arch->s.empty()) {
            err = o.model + " has no general.architecture";
            return false;
        }
        lines = kv_plan_lines(o.model, arch->s, plan_shape(file, arch->s), o.kv_format, o.cache_bias, kMetal);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

// The engine for a model file: its general.architecture says which.
std::unique_ptr<Engine> Engine::open(const Options& o) {
    const Shards file(o.model);
    const MetaValue* arch = file.get("general.architecture");
    const std::string name = arch ? arch->s : std::string();
    // Clover is a qwen35moe model trained to also guess a block of tokens at once (Qwen35)
    const bool qwen35 = arch_qwen35(name);
    // which caches and whether the cache bias a model type takes: kv_rules.hpp, which --plan asks too
    if (const std::string why = kv_type_refusal(name, o.kv_format, o.cache_bias, kMetal); !why.empty())
        throw std::runtime_error(why);
    if (!arch_runs(name)) throw std::runtime_error(arch_refusal(o.model, name));
    const auto make = [&]() -> std::unique_ptr<Engine> {
        if (name == "glm5-next" || name == "glm5next") return std::make_unique<Glm5Next>();   // Unsloth: no hyphen
        if (qwen35) return std::make_unique<Qwen35>();
        if (name == "gemma4") return std::make_unique<Gemma4>();
        if (name == "deepseek4") return std::make_unique<DeepSeek4>();
        if (name == "lfm2moe") return std::make_unique<Lfm2Moe>();
        if (name == "flint") return std::make_unique<Flint>();
        if (name == "kolibri1") return std::make_unique<Kolibri1>();
        // Unsloth's looped layout and mainline llama.cpp's (Unsloth's root files since 23 November 2026): one engine
        if (name == "inkling2" || name == "inkling2_loop") return std::make_unique<Inkling2>();
        if (name == "nemochonk") return std::make_unique<NemoChonk>();
        throw std::runtime_error(o.model + " is a '" + name + "' model, which this engine does not run");
    };
    int cards = 1, devices = 1;
    if (!o.layer_split.empty()) ck(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
    cards = devices;
    // STRATA_POLY_CARDS=N: a split's N parts on the devices there are, in turn, so that a split is tried on one card
    if (const char* v = std::getenv("STRATA_POLY_CARDS"); v && !o.layer_split.empty()) cards = std::max(1, std::atoi(v));
    std::vector<int> starts;
    // the split below counts the file's block_count, which in this layout counts the looped layers once, not as they run
    if (cards > 1 && name == "inkling2_loop")
        throw std::runtime_error(o.model + ": a split across cards is not built for the inkling2_loop layout");
    if (cards > 1) {
        const MetaValue* blocks = file.get(name + ".block_count");
        const MetaValue* nextn = file.get(name + ".nextn_predict_layers");
        if (!blocks) throw std::runtime_error("the GGUF has no " + name + ".block_count");
        int was = 0;
        ck(cudaGetDevice(&was), "cudaGetDevice");
        starts = layer_starts(o.layer_split, file, (int) blocks->u - (nextn ? (int) nextn->u : 0), cards);
        ck(cudaSetDevice(was), "cudaSetDevice");
    }
    // STRATA_BLOCKING_SYNC=1: the thread that waits for the card sleeps on it instead of spinning (a laptop whose
    // CPU shares the card's heat); a wake costs some microseconds a wait.
    if (const char* v = std::getenv("STRATA_BLOCKING_SYNC"); v && std::atoi(v) != 0) {
        int was = 0;   // an unsplit engine loads on the caller's card: leave it selected
        ck(cudaGetDevice(&was), "cudaGetDevice");
        for (int d = 0; d < std::max(1, devices); ++d) {
            ck(cudaSetDevice(d), "cudaSetDevice");
            if (cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync) != cudaSuccess) {
                cudaGetLastError();
                std::fprintf(stderr, "strata-poly: card %d: could not set blocking sync\n", d);
            }
        }
        ck(cudaSetDevice(was), "cudaSetDevice");
    }
    if (starts.empty()) {
        std::unique_ptr<Engine> engine = make();
        engine->load(o);
        return engine;
    }

    // a card after another, each with the next run of layers; the last one has the output and the draft block
    std::unique_ptr<Engine> first;
    Engine* prev = nullptr;
    for (size_t k = 0; k < starts.size(); ++k) {
        std::unique_ptr<Engine> e = make();
        const bool last = k + 1 == starts.size();
        Options so = o;
        if (!last) {
            so.draft = false;
            so.draft_model.clear();
        }
        if (first) {
            so.window = first->opt_.window;   // every card's windows are the first one's
            e->workers_ = first->workers_;
        }
        e->lo_ = starts[k];
        e->end_ = last ? -1 : starts[k + 1];
        e->split_ = true;
        ck(cudaSetDevice((int) k % devices), "cudaSetDevice");
        try {
            e->load(so);
        } catch (const std::runtime_error& err) {
            throw std::runtime_error("card " + std::to_string(k) + ": " + err.what());
        }
        Engine* at = e.get();
        if (prev) prev->next_ = std::move(e);
        else first = std::move(e);
        prev = at;
    }
    ck(cudaSetDevice(0), "cudaSetDevice");
    int k = 0;
    for (const Engine* e = first.get(); e; e = e->next_.get(), ++k)
        std::fprintf(stderr, "strata-poly: layers %d to %d on card %d: %d of %d routed experts in VRAM (%.1f GiB)\n",
                     e->lo_, e->hi_ - 1, k, e->cached_, e->n_moe_ * e->n_expert_, double(e->exp_at_) / double(1ull << 30));
    return first;
}

// The file a tensor is in.
const Shards& Engine::home(const TensorInfo& t) const {
    return block_ && gg_->find(t.name) != &t ? *block_ : *gg_;
}

// A tensor to VRAM.  It goes as the file has it when the kernels compute with that type.  Otherwise it is
// converted on the way: to F32 where a kernel reads floats, to BF16 for a matrix.  `fix` is applied to every
// value, which also takes the float path.  While dense_ is null the call only adds up the arena (load() runs the
// model's tensors through twice).
Dev Engine::upload(const TensorInfo* t, const std::string& name, int64_t n_in, int64_t n_out, Want want,
                   float (*fix)(float)) {
    if (!t) throw std::runtime_error("the GGUF has no tensor " + name);
    const uint64_t rest = t->elements() / std::max<uint64_t>(t->shape[0], 1);
    if ((int64_t) t->shape[0] != n_in || (int64_t) rest != n_out)
        throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected [" + std::to_string(n_in) + ", " +
                                 std::to_string(n_out) + "]");
    const size_t bytes = home(*t).payload(*t), count = (size_t) t->elements();
    if (dense_) uploaded_.emplace_back(home(*t).data(*t), bytes);
    if (want == kGuessMat && !fix && n_in % ggml_blck_size(GGML_TYPE_Q4_0) == 0 &&
        ggml_get_type_traits((ggml_type) t->type)->to_float) {
        const size_t row = ggml_row_size(GGML_TYPE_Q4_0, n_in), out = row * (size_t) n_out;
        const Dev d{dense_ ? dense_ + dense_at_ : nullptr, (uint32_t) GGML_TYPE_Q4_0, (int) n_in, (int) n_out};
        dense_at_ += pad(out) + kTail;
        if (!dense_) return d;
        if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
        // a few thousand rows at a time, to floats and to Q4_0, on threads of their own: the engine's are not
        // started yet
        const size_t in_row = bytes / (size_t) n_out, rows = 4096;
        std::vector<uint8_t> q(out);
        std::vector<float> f(rows * (size_t) n_in);
        const ggml_to_float_t to_float = ggml_get_type_traits((ggml_type) t->type)->to_float;
        const uint8_t* src = (const uint8_t*) home(*t).data(*t);
        Workers pool(std::max(1u, std::thread::hardware_concurrency() / 2));
        for (size_t r0 = 0; r0 < (size_t) n_out; r0 += rows) {
            const size_t m = std::min(rows, (size_t) n_out - r0);
            pool.run((int) ((m + 255) / 256), [&](int k) {
                const size_t a = (size_t) k * 256, b = std::min(m, a + 256);
                to_float(src + (r0 + a) * in_row, f.data() + a * n_in, (int64_t) ((b - a) * n_in));
                ggml_quantize_chunk(GGML_TYPE_Q4_0, f.data() + a * n_in, q.data() + (r0 + a) * row, 0,
                                    (int64_t) (b - a), n_in, nullptr);
            });
        }
        h2d(d.p, q.data(), out);
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_balanced) drop_file_pages(src, bytes);
#endif
        return d;
    }
    const bool as_is = !fix && (t->type == kTypeF32 || (want != kF32 && t->type == kTypeBF16) ||
                                (want == kAnyMat && kernels::native_mmvq_supported((int) t->type)));
    const uint32_t type = as_is ? t->type : want == kF32 ? kTypeF32 : kTypeBF16;
    const size_t out = as_is ? bytes : count * (type == kTypeF32 ? sizeof(float) : sizeof(uint16_t));
    if (type == kTypeBF16) bf16_max_ = std::max(bf16_max_, count);
    const Dev d{dense_ ? dense_ + dense_at_ : nullptr, type, (int) n_in, (int) n_out};
    dense_at_ += pad(out) + kTail;
    if (!dense_) return d;
    if (dense_at_ > dense_bytes_) throw std::logic_error("the dense arena is too small for " + t->name);
    if (as_is) {
        h2d(d.p, home(*t).data(*t), bytes);
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_balanced) drop_file_pages(home(*t).data(*t), bytes);
#endif
        return d;
    }

    std::vector<float> f(count);
    const ggml_type_traits* traits = ggml_get_type_traits((ggml_type) t->type);
    if (t->type == kTypeF32) std::memcpy(f.data(), home(*t).data(*t), bytes);
    else if (traits && traits->to_float) traits->to_float(home(*t).data(*t), f.data(), (int64_t) count);
    else throw std::runtime_error(t->name + " is " + shape_of(*t) + ", a type this engine cannot read");
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced) drop_file_pages(home(*t).data(*t), bytes);
#endif
    if (fix)
        for (float& v : f) v = fix(v);
    if (type == kTypeF32) {
        h2d(d.p, f.data(), out);
        return d;
    }
    std::vector<ggml_bf16_t> h(count);
    ggml_fp32_to_bf16_row(f.data(), h.data(), (int64_t) count);
    h2d(d.p, h.data(), out);
    return d;
}

int64_t Engine::vram_free_mib() const {
    OnCard here(device_, split_);
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t mib = (int64_t) (free_b >> 20);
    return next_ ? std::min(mib, next_->vram_free_mib()) : mib;
}

// Experts go to VRAM by use per byte when there are counts, the profile's and this run's, and otherwise the same
// number from every layer.
//
// The cache takes what is free but for a reserve.  What the engine allocates after it comes out of the reserve:
// the recorded launches and a library's work space took 180 MiB of an 8 GB card in the first request.  Unless the
// caller names it, the reserve is a thirty-second of the card, between 256 and 768 MiB (mind_vram() keeps what is
// free near half of it later), or a sixteenth when the machine's RAM is within 5 GiB of the model's files
// (default_reserve_mib()).  Under Windows a card that is asked for more than it has does not refuse: memory
// moves to the system's, and an answer came at 13 tokens/s where it comes at 30.
//
// The line was 4 GiB while the two staging chunks held 1 GiB of pinned memory by now; they hold 128 MiB, and
// the line moved with them, so that the same PC in the same state keeps the reserve it had.
void Engine::fill_expert_cache() {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const size_t ram = ram_available(), files = gg_->bytes() + (dg_ ? dg_->bytes() : 0);
    ram_tight_ = ram > 0 && files + (5ULL << 30) > ram;
    // 256 MiB at least, whatever was asked: the launches recorded later take theirs out of the reserve (mind_vram())
    reserve_mib_ = opt_.vram_reserve_mib >= 0 ? std::max(opt_.vram_reserve_mib, 256) :
#if defined(STRATA_GPU_METAL)
                   opt_.metal_balanced ? 256 :
#endif
                   default_reserve_mib(total_b, ram_tight_);
    size_t reserve = size_t(reserve_mib_) << 20;
    // The first time the pool claims what the card has but the margin (the reserve), for the whole run, and no more
    // than the model can use (below, where the experts' bytes are known): from then on the cache and the rows share it.
    // A later call (resize_cache()) divides what the pool holds again.
    const bool claim_later = pool_on_ && !pool_claimed_;
    // the staging buffer is mapped later in load(), from the pool: its narrow size stays out of the cache
    const size_t stage_slack = (size_t(opt_.stage_mib > 0 ? opt_.stage_mib : 128) + 8) << 20;
    if (pool_on_ && !claim_later) {
        free_b = vpool_bytes();
        reserve = stage_map_.base ? 0 : stage_slack;
    }
    if (!claim_later && free_b <= reserve) return;

    // Count how many logical layers reuse each physical expert layer (e.g., 3x for Inkling's looped core).
    std::vector<int> layer_uses(layers_.size(), 0);
    for (int l = lo_; l < hi_; ++l)
        if (layers_[(size_t) l].moe) ++layer_uses[(size_t) expert_layer(l)];
    for (int& u : layer_uses)
        if (u <= 0) u = 1;

    struct Cand {
        int il, e;
        size_t bytes;
        double value;
    };
    std::vector<Cand> cands;
    std::vector<size_t> sizes;   // the slot sizes there are; a layer's place among them is its trade number
    size_t all = 0;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe || !owns_experts((size_t) il) ||
            (!L.bf16_card && (L.cpu_only || !card_expert_type((int) L.gu_type) || !card_expert_type((int) L.u_type) ||
                              !card_expert_type((int) L.d_type))))
            continue;
        // A slot is a whole number of blocks of each of the experts' types, so the slots of a layer that lie one
        // behind the other are the matrices of one launch (moe_rows()), and of 8 bytes, which keeps every block
        // where its type may be read.
        const size_t unit = std::lcm(std::lcm(std::lcm(ggml_type_size((ggml_type) L.gu_type),
                                                       ggml_type_size((ggml_type) L.u_type)),
                                              ggml_type_size((ggml_type) L.d_type)),
                                     L.bf16_card ? size_t(256) : size_t(8));   // H1: 256, for 16-byte loads (below)
        const size_t bytes = (L.gu2() + L.d_bytes + kTail + unit - 1) / unit * unit;
        L.slot_bytes = bytes;
        if (std::find(sizes.begin(), sizes.end(), bytes) == sizes.end()) sizes.push_back(bytes);
        L.trade = (int) (std::find(sizes.begin(), sizes.end(), bytes) - sizes.begin());
        slot_max_ = std::max(slot_max_, bytes);
        // H1: a bf16_card layer starts with its bf16_slots_ most used experts, ahead of every other candidate; the
        // answer's swaps (follow()) keep the hottest in those slots, and grow_cache() weighs the rest by use per byte.
        // Its others are not candidates here: with nothing used yet, all would tie, and the tie goes by expert number.
        std::vector<int> first_bf;
        if (L.bf16_card) {
            first_bf.resize((size_t) n_expert_);
            std::iota(first_bf.begin(), first_bf.end(), 0);
            const auto use_of = [&](int e) {
                const size_t i = (size_t) il * n_expert_ + e;
                return (prior_.empty() ? 0 : prior_[i]) + use_[i];
            };
            std::stable_sort(first_bf.begin(), first_bf.end(), [&](int a, int b) { return use_of(a) > use_of(b); });
            first_bf.resize((size_t) std::min(bf16_slots_, n_expert_));
        }
        // When embedded MTP draft layer (il == n_layer_) has MoE experts and fits within <= 30% of available VRAM,
        // prioritize keeping all of its experts VRAM-resident so draft_step runs 100% on GPU (draft_card: <0.5 ms/draft,
        // zero CPU/disk stalls), unlocking full multi-token speculative windows!
        static const bool env_pin_draft = [] {
            const char* v = std::getenv("STRATA_PIN_DRAFT_EXPERTS");
            return v && v[0] != '0';
        }();
        const size_t avail_vram = free_b > reserve ? free_b - reserve : (size_t) 0;
        const bool pin_draft_layer = env_pin_draft && draft_ && il == n_layer_ && !L.bf16_card &&
                                     (size_t) n_expert_ * bytes * 10 <= avail_vram * 3;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            all += bytes;
            if (L.bf16_card) {
                if (std::find(first_bf.begin(), first_bf.end(), e) != first_bf.end())
                    cands.push_back({il, e, bytes, 1e300});
                else
                    cands.push_back({il, e, bytes, -1e100 + used / (double) bytes});
                continue;
            }
            if (pin_draft_layer) {
                cands.push_back({il, e, bytes, 1e200 + used / (double) bytes});
                continue;
            }
            cands.push_back({il, e, bytes, used / (double) bytes});
        }
    }

    n_trade_ = (int) sizes.size();
    if (claim_later) {
        // What the engine can use is every expert's slot, the attention caches' whole address range and 512 MiB for the
        // staging buffer and the rounding: a card that holds more than that keeps the rest for its other programs.
        size_t kv_total = 0;
        for (const Kv& k : kv_) kv_total += k.reserved;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) kv_total += k.reserved;
        const size_t limit = all + 256 + kv_total + (size_t(512) << 20);
        size_t by_budget = 0;
        const bool budgeted = vpool_claim_to_budget(reserve, limit, by_budget);
        if (!budgeted) vpool_claim(std::min(free_b > reserve ? free_b - reserve : (size_t) 0, limit));
        pool_claimed_ = vpool_bytes() > 0;   // a card with nothing to spare keeps the maps that create their handles
        std::fprintf(stderr, "strata-poly: VRAM pool: %zu MiB claimed for the run (the card had %zu MiB free; margin left "
                             "outside it %d MiB, %s; the most the model can use: %zu MiB)\n",
                     vpool_bytes() >> 20, free_b >> 20, reserve_mib_,
                     budgeted ? "under the OS's budget for this process" : "of the card's free VRAM", limit >> 20);
        free_b = vpool_bytes();
        reserve = stage_map_.base ? 0 : stage_slack;
        if (free_b <= reserve) return;
    }
    // sized again (resize_cache()), it is no larger than load() made it, or than its addresses with VMM
    const size_t most = vmm_ ? std::min(all, total_b) :
#if defined(STRATA_GPU_METAL)
                       opt_.metal_balanced ? all :
#endif
                       full_bytes_ > 0 ? full_bytes_ : all;
    size_t arena = std::min({all, free_b - reserve, arena_.base ? arena_.reserved - 256 : most});
#if defined(STRATA_GPU_METAL)
    size_t metal_cap = 0, metal_stage_need = 0;
    if (opt_.metal_balanced) {
        for (const Layer& L : layers_) {
            if (!L.moe) continue;
            drop_file_pages(L.exp_gate, (size_t) n_expert_ * L.gu_stride);
            if (L.gu_stride == L.gu_bytes && L.u_bytes > 0) drop_file_pages(L.exp_up, (size_t) n_expert_ * L.u_stride);
            drop_file_pages(L.exp_down, (size_t) n_expert_ * L.d_bytes);
        }
        metal_cap = metal_cache_limit_ != SIZE_MAX ? metal_cache_limit_ : metal_host_headroom();
        arena = std::min(arena, metal_cap > 256 ? metal_cap - 256 : 0);
        if (arena < all) {
            if (mmq_ && !stage_) metal_stage_need += stage_bytes_ + 256 + kTail + 2 * chunk_bytes_;
            if (!swap_ && opt_.expert_swaps > 0) metal_stage_need += (size_t) opt_.expert_swaps * slot_max_;
            if (metal_cache_limit_ == SIZE_MAX && !recorded_)
                metal_stage_need += size_t(scratch_at_) * sizeof(float) + state_n_ * sizeof(float) + (size_t(512) << 20);
            else if (arena > (size_t(512) << 20))
                metal_stage_need += kMetalRefillCushion;
            arena = arena > metal_stage_need ? arena - metal_stage_need : 0;
        }
    }
#endif
    if (arena == 0) return;
    if (vmm_) {   // in pieces, so that it can give some up to the attention caches (shrink_cache()) and grow
        if (!arena_.base) vmm_reserve(arena_, most + 256);   // addresses only: grow_cache() maps more of them
        try {
            vmm_map(arena_, arena + 256, kArenaPiece, "the expert cache");
        } catch (const std::runtime_error&) {   // the card may not have it all (grow_cache() is just as tolerant)
            arena = arena_.mapped > 256 ? arena_.mapped - 256 : 0;
            if (arena == 0) return;
        }
        exp_ = (uint8_t*) arena_.base;
        budget_ = free_b - reserve + other_rows();   // when it holds every expert, the rest goes to the rows first
        for (const Kv& k : kv_) budget_ += k.mapped;
    } else {
        exp_ = (uint8_t*) dmalloc(arena + 256, "the expert cache");
    }
#if defined(STRATA_GPU_METAL)
    metal_cache_bytes_ = arena + 256;
    if (!opt_.metal_balanced)
#endif
    zero_vram(exp_, arena + 256);   // the slots' tails stay zero (kTail)
    // When VRAM holds >= 60% of the model's experts (e.g., 16-20 GB desktop GPU), prefer higher-reuse / smaller-byte
    // layers and pack whole layers on ties (a.il before a.e) to maximize 100%-cached layers and hybrid call-major runs.
    // When VRAM holds < 100% of experts, reserve a balanced per-layer floor first so trailing layers never drop to 0
    // VRAM experts and starve --cache-bias during decode (fixes 16 GB decode trailing 12 GB).
    // On partial-VRAM hosts (< 60%, e.g., Steam Deck APU or 4-12 GB cards), spread ties round-robin across layers.
    bool has_looped = false;
    for (int u : layer_uses)
        if (u > 1) { has_looped = true; break; }
    // Pack whole layers only when VRAM holds >= 82% of experts on discrete CUDA non-looped models (avoiding the
    // 60-75% starvation cliff where ~40% of layers are left at minimal residency while full layers are frozen from
    // donating cold slots), or >= 60% on looped models (Inkling-2, where core layers execute 3x per token) and
    // unified-memory HIP APUs (where 100% resident layers skip host-side staging on prefill while the raised
    // floor_per_layer + 75% keep_full_layers protect decode).
#if defined(__HIPCC__)
    const bool whole_layers = all > 0 && (arena * 5 >= all * 3);
#else
    const bool whole_layers = all > 0 && (has_looped ? (arena * 5 >= all * 3) : (arena * 100 >= all * 82));
#endif
    std::vector<Cand> taken;
    size_t room = arena;
    if (bf16_card_any_) room = room > 256 ? room - 256 : 0;   // H1: a pad before the first BF16 slot (below)
    size_t bf_room = arena / 4;   // H1: what the BF16 slots a fill starts with may take: a smaller card keeps its NVFP4
    if (whole_layers) {
        std::vector<uint8_t> picked(cands.size(), 0);
        if (arena < all && n_expert_ > 0) {
            const int floor_per_layer = std::min(n_expert_ / 3, std::max(n_used_ * 4, 24));
            std::vector<size_t> order(cands.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](size_t ia, size_t ib) {
                const Cand& a = cands[ia];
                const Cand& b = cands[ib];
                return a.value != b.value ? a.value > b.value : a.e < b.e;
            });
            std::vector<int> layer_got(layers_.size(), 0);
            for (size_t idx : order) {
                const Cand& c = cands[idx];
                if (layers_[(size_t) c.il].bf16_card) continue;
                if (layer_got[(size_t) c.il] >= floor_per_layer) continue;
                if (c.bytes > room) continue;
                room -= c.bytes;
                picked[idx] = 1;
                ++layer_got[(size_t) c.il];
                taken.push_back(c);
            }
        }
        std::vector<size_t> rem;
        rem.reserve(cands.size());
        for (size_t idx = 0; idx < cands.size(); ++idx) {
            if (picked[idx]) continue;
            Cand& c = cands[idx];
            if (c.value < 1e200) {
                const double l_mult = (double) layer_uses[(size_t) c.il];
                if (c.value <= -1e50) {
                    const double u_per_b = c.value + 1e100;
                    c.value = -1e100 + u_per_b * l_mult;
                } else if (c.value > 0.0) {
                    c.value *= l_mult;
                } else {
                    c.value = (l_mult / (double) c.bytes) * 1e-12;
                }
            }
            rem.push_back(idx);
        }
        std::stable_sort(rem.begin(), rem.end(), [&](size_t ia, size_t ib) {
            const Cand& a = cands[ia];
            const Cand& b = cands[ib];
            if (a.value != b.value) return a.value > b.value;
            return a.il != b.il ? a.il < b.il : a.e < b.e;
        });
        for (size_t idx : rem) {
            const Cand& c = cands[idx];
            if (layers_[(size_t) c.il].bf16_card && c.value > 0.0) {
                if (c.bytes > bf_room) continue;
                bf_room -= c.bytes;
            }
            if (c.bytes > room) continue;
            room -= c.bytes;
            taken.push_back(c);
        }
    } else {
        std::stable_sort(cands.begin(), cands.end(),
                         [](const Cand& a, const Cand& b) { return a.value != b.value ? a.value > b.value : a.e < b.e; });
        for (const Cand& c : cands) {
            if (layers_[(size_t) c.il].bf16_card && c.value > 0.0) {
                if (c.bytes > bf_room) continue;
                bf_room -= c.bytes;
            }
            if (c.bytes > room) continue;   // a smaller expert of another layer may still fit
            room -= c.bytes;
            taken.push_back(c);
        }
    }
    // Place 100%-cached higher-reuse non-BF16 layers at the front of the arena and partially-cached / BF16 layers
    // at the tail (with one 256-byte align before the contiguous BF16 block).  That way shrink_cache() trims
    // partially-cached / BF16 slots from the tail first instead of poking holes in fully-cached layers.
    std::vector<int> taken_cnt(layers_.size(), 0);
    for (const Cand& c : taken) ++taken_cnt[(size_t) c.il];
    std::sort(taken.begin(), taken.end(), [&](const Cand& a, const Cand& b) {
        const bool fa = layers_[(size_t) a.il].bf16_card, fb = layers_[(size_t) b.il].bf16_card;
        if (fa != fb) return !fa;
        if (!fa) {
            const bool full_a = taken_cnt[(size_t) a.il] == n_expert_;
            const bool full_b = taken_cnt[(size_t) b.il] == n_expert_;
            if (full_a != full_b) return full_a;
            if (layer_uses[(size_t) a.il] != layer_uses[(size_t) b.il])
                return layer_uses[(size_t) a.il] > layer_uses[(size_t) b.il];
        }
        return a.il != b.il ? a.il < b.il : a.e < b.e;
    });
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
        if (L.bf16_card) exp_at_ = (exp_at_ + 255) & ~(size_t) 255;
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += c.bytes;
        const size_t e = (size_t) c.e;
        const uint8_t* g_src = L.exp_gate + e * L.gu_stride;
        const uint8_t* u_src = L.u_bytes > 0 ? L.exp_up + e * L.u_stride : nullptr;
        const uint8_t* d_src = L.exp_down + e * L.d_bytes;
        h2d(s, g_src, L.gu_bytes);
        if (L.u_bytes > 0) h2d(s + L.gu_bytes, u_src, L.u_bytes);
        h2d(s + L.gu2(), d_src, L.d_bytes);
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_balanced) {
            const size_t used = L.gu2() + L.d_bytes;
            if (c.bytes > used) {
                if (void* hv = gpu::host_view(s + used)) std::memset(hv, 0, c.bytes - used);
                else zero_vram(s + used, c.bytes - used);
            }
            drop_file_pages(g_src, L.gu_bytes);
            if (L.u_bytes > 0) drop_file_pages(u_src, L.u_bytes);
            drop_file_pages(d_src, L.d_bytes);
        }
#endif
        L.slot[e] = s;
        ++cached_;
    }
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced) {
        if (arena + 256 > exp_at_) {
            if (void* hv = gpu::host_view(exp_ + exp_at_)) std::memset(hv, 0, arena + 256 - exp_at_);
            else zero_vram(exp_ + exp_at_, arena + 256 - exp_at_);
        }
        const size_t used_host = exp_at_ + 256 + metal_stage_need;
        metal_warm_bytes_ = arena == all && metal_cap > used_host ? metal_cap - used_host : 0;
        for (const Layer& L : layers_) {
            if (!L.moe) continue;
            drop_file_pages(L.exp_gate, (size_t) n_expert_ * L.gu_stride);
            if (L.gu_stride == L.gu_bytes && L.u_bytes > 0) drop_file_pages(L.exp_up, (size_t) n_expert_ * L.u_stride);
            drop_file_pages(L.exp_down, (size_t) n_expert_ * L.d_bytes);
        }
    }
#endif
    if (full_bytes_ == 0) {
        full_bytes_ = arena;
        full_cached_ = cached_;
    }
}

void Engine::ensure_stage() {
    if (!mmq_ || stage_) return;
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && all_cached()) return;
#endif
    if (stage_wide_ > stage_narrow_) {
        vmm_reserve(stage_map_, stage_wide_ + 256 + kTail);
        // with the pool the buffer comes out of it, and out of the expert cache when the pool lacks the room
        if (pool_on_ && pool_claimed_ && exp_) {
            const size_t need = up_to(stage_narrow_ + 256 + kTail, pg_);
            if (need > vpool_bytes()) shrink_cache(need - vpool_bytes());
        }
        vmm_map(stage_map_, stage_narrow_ + 256 + kTail, SIZE_MAX, "the expert staging buffer");
        stage_ = (uint8_t*) stage_map_.base;
    } else {
        stage_ = (uint8_t*) dmalloc(stage_bytes_ + 256 + kTail, "the expert staging buffer");
    }
    for (int b = 0; b < 2; ++b) h_stage_[b] = (uint8_t*) hmalloc(chunk_bytes_, "pinned memory");
}

// The thread and the stream that bring experts into the cache while an answer is written (follow()).
void Engine::start_swaps() {
    if (swap_ || cached_ == 0 || opt_.expert_swaps == 0) return;
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced && all_cached()) return;
#endif
    swap_ = std::make_unique<Swap[]>((size_t) opt_.expert_swaps);
    cudaStream_t up = nullptr;
    ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
    swap_st_ = up;
    for (; n_swap_ < opt_.expert_swaps; ++n_swap_)
        ck(cudaEventCreateWithFlags(&swap_[(size_t) n_swap_].done, cudaEventDisableTiming), "cudaEventCreate");
    for (int b = 0; b < kSwapPins; ++b) {
        swap_pin_[b] = (uint8_t*) hmalloc(slot_max_, "pinned memory");
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        swap_pin_ev_[b] = ev;
    }
    recent_.assign(use_.size(), 0.f);
    coming_.assign(use_.size(), 0);
    follower_ = std::thread([this] { follow_loop(); });
}

// The cache gives up what it has and is filled again for another reserve.  The experts on their way into it
// arrive first: their slots are about to go.
void Engine::resize_cache(int mib) {
    for (Engine* e = this; e; e = e->next_.get()) e->resize_card_cache(mib);
}

void Engine::resize_card_cache(int mib) {
    if (!opt_.gpu_experts || n_moe_ == 0) return;
    // As shrink_cache(): a frozen answer's cache does not change under it (the vram API resizes between
    // requests; unfreeze_experts() ends the freeze before one begins).
    if (freeze_experts_) return;
    OnCard here(device_, split_);
#if defined(STRATA_GPU_METAL)
    // Every Metal graph retains its indirect resources, including in the legacy memory mode.
    metal_sync_memory();
    metal_invalidate_graphs();
#endif
    ck(cudaStreamSynchronize(cs(st_)), "resize");
    const auto failed = [&] {
        std::lock_guard<std::mutex> l(swap_m_);
        return !swap_error_.empty();
    };
    for (int j = 0; j < n_swap_; ++j)   // one that is asked for is the follower's, now or in a moment
        while (swap_[(size_t) j].at.load() == Swap::kAsked && !failed()) std::this_thread::yield();
    if (failed()) throw std::runtime_error("expert upload: " + swap_error_);
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "resize");
    for (int j = 0; j < n_swap_; ++j) swap_[(size_t) j].at.store(Swap::kFree);
    std::fill(coming_.begin(), coming_.end(), (uint8_t) 0);
    for (Layer& L : layers_) std::fill(L.slot.begin(), L.slot.end(), nullptr);
    refill_.clear();
    staged_il_ = -1;
    cached_ = 0;
    exp_at_ = 0;
    if (exp_ && vmm_) {
        vmm_unmap(arena_, 0);
        exp_ = nullptr;
    } else if (exp_) {
        dev_allocs_.erase(std::find(dev_allocs_.begin(), dev_allocs_.end(), (void*) exp_));
        ck(cudaFree(exp_), "resize");
        exp_ = nullptr;
    }
#if defined(STRATA_GPU_METAL)
    metal_cache_bytes_ = 0;
#endif
    opt_.vram_reserve_mib = mib < 0 ? asked_reserve_mib_ : mib;
    fill_expert_cache();
    ensure_stage();
    start_swaps();
}

// The launches the engine records as it runs take VRAM after the cache was sized: 180 to 200 MiB of an 8 GB card,
// most of it in the first request.  That is what the reserve is for.  From the second request on the cache keeps
// `keep` free: the reserve the caller named, else half the one it was filled for and 128 MiB at least, or the
// whole of it when the PC's RAM is tight for the model (default_reserve_mib(): with the reserve named, the laptop
// read as the release did; with half of it kept, 7% to 14% slower) or the GPU shares the system's memory (the half
// given back would be GTT the Deck's desktop needs: kSharedReserveMib).  It gives back what another program took, its
// least used experts, and takes VRAM that came free again for the most used experts it lacks.  Filled again
// whole it went down with every program that held VRAM a moment, and never came back up.
bool Engine::mind_vram() {
    bool changed = false;
    for (Engine* e = this; e; e = e->next_.get()) changed = e->mind_card_vram() || changed;
    return changed;
}

bool Engine::mind_card_vram() {
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced) return metal_mind_memory();
#endif
    if (!exp_ || reserve_mib_ <= 0) return false;
    // As shrink_cache(): a frozen answer's cache is the one its first token saw.
    if (freeze_experts_) return false;
    OnCard here(device_, split_);
    if (pool_on_) {
        // The pool is the cache's and the rows': what the rows gave back (trim_kv()) goes to the experts the cache
        // lacks that are used most.  Nothing outside the pool is looked at: the margin stays where it was left.
        if (minds_++ == 0) return false;   // nothing is recorded before the first request
        // Two steps of the rows' growth stay in it (kv_step_bytes()), so that an answer that goes on does not take
        // experts out again
        const size_t have = vpool_bytes(), slack = 2 * kv_step_bytes();
        return have >= slack + (16u << 20) && grow_cache(have - slack) > 0;
    }
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    const int64_t free = (int64_t) (free_b >> 20);   // this card's
    if (!vmm_) {   // a cache in one allocation is filled again
        if (free >= reserve_mib_ / 4) return false;
        resize_card_cache(opt_.vram_reserve_mib);
        return true;
    }
    if (minds_++ == 0) return false;   // nothing is recorded before the first request
    const bool wddm_guard =
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
        total_b >= (15ULL << 30);
#else
        false;
#endif
    const int64_t keep = opt_.vram_reserve_mib >= 0 || ram_tight_ || shares_memory() || wddm_guard
                             ? reserve_mib_
                             : std::max(reserve_mib_ / 2, 128);
    if (free < keep / 2) {
        shrink_cache(size_t(keep - free) << 20);
        held_is_budget();
        return true;
    }
    return free >= keep + (int64_t) (kArenaPiece >> 20) && grow_cache(size_t(free - keep) << 20) > 0;
}

// A read of several calls copies each layer's experts that are not cached through the staging buffer, a round
// at a time, and again for each call: at 1 GiB, a layer of GLM 5.3 Flash Q2_K (about 2.4 GiB) went through in
// three rounds a call.  For the read the buffer grows to stage_wide_, which holds the layer, with VRAM the
// expert cache gives up (its least used experts) when the card has not that much free; narrow_stage() gives it
// back.  VRAM the card does not give leaves the buffer as it was.
void Engine::widen_stage() {
    if (stage_lent_ || stage_wide_ <= stage_narrow_) return;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
    ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");
    const size_t align = pool_on_ ? pg_ : grain_;
    const size_t cur_mapped = stage_map_.mapped;
    const size_t max_target = up_to(stage_wide_ + 256 + kTail, align);
    if (max_target <= cur_mapped) return;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (pool_on_) free_b = vpool_bytes();   // what the card has is the pool's
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;

    // When most MoE layers are already 100% cached in VRAM and stage_narrow_ can already ping-pong the uncached
    // layers (via Primo round-major), never evict cached experts from VRAM just to widen stage_: doing so evicts
    // hot/looped cached layers and destroys hybrid call-major execution.  Only widen into genuinely free VRAM.
    int n_moe_l = 0, n_full_l = 0;
    size_t max_uncached_exp = 0;
    for (int il = lo_; il < hi_; ++il) {
        const Layer& L_at = layers_[(size_t) il];
        if (!L_at.moe) continue;
        ++n_moe_l;
        if (layer_all_cached(il)) {
            ++n_full_l;
        } else {
            const Layer& L = layers_[(size_t) expert_layer(il)];
            max_uncached_exp = std::max(max_uncached_exp, L.gu_step + L.d_bytes);
        }
    }
    const size_t guard_tail = pad(256 + kTail);
    const size_t narrow_half = stage_narrow_ > guard_tail ? ((stage_narrow_ - guard_tail) / 2) & ~size_t(255) : 0;
    const bool keep_cache = n_moe_l > 0 && n_full_l * 2 >= n_moe_l && max_uncached_exp > 0 &&
                            narrow_half >= 2 * max_uncached_exp;

    size_t target = max_target;
    stage_cut_ = 0;
    if (keep_cache) {
        // Never dip into reserve_mib_ (WDDM / OS / cuBLAS / KV growth headroom): only use headroom strictly above it.
        const size_t keep_free = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20);
        const size_t avail = free_b > keep_free ? (free_b - keep_free) & ~(align - 1) : 0;
        const size_t want_extra = std::min(max_target - cur_mapped, avail);
        if (want_extra == 0) return;
        target = cur_mapped + want_extra;
    } else if (exp_ && free_b < (max_target - cur_mapped) + quarter) {
        const size_t had = arena_.mapped;
        shrink_cache((max_target - cur_mapped) + quarter - free_b);
        held_is_budget();
        stage_cut_ = had - arena_.mapped;
    }
    stage_lent_ = true;   // narrow_stage() gives back what was cut even if the map below fails
    try {
        vmm_map(stage_map_, target, SIZE_MAX, "the expert staging buffer");
    } catch (const std::runtime_error&) {
        narrow_stage();
        return;
    }
    stage_bytes_ = std::min(stage_wide_, stage_map_.mapped > 256 + kTail ? stage_map_.mapped - (256 + kTail) : stage_narrow_);
    staged_il_ = -1;
}

// The read is done: the staging buffer goes back to stage_narrow_, and the expert cache takes back what it gave
// up for it, the most used experts it lacks.
void Engine::narrow_stage() {
    if (!stage_lent_) return;
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "the expert staging buffer");
    ck(cudaStreamSynchronize(cs(st_)), "the expert staging buffer");
    vmm_unmap(stage_map_, stage_narrow_ + 256 + kTail);
    stage_bytes_ = stage_narrow_;
    staged_il_ = -1;
    stage_lent_ = false;
    if (exp_ && stage_cut_ > 0) grow_cache(stage_cut_, true);
    stage_cut_ = 0;
}

// The cache's VRAM and the attention caches' as they are now become the budget cover() keeps them to.
void Engine::held_is_budget() {
    budget_ = arena_.mapped + other_rows();
    for (const Kv& k : kv_) budget_ += k.mapped;
}

float* Engine::seq_state(int s, const float* p) const {
    const float* base = s == bound_ ? state_ : seqs_[(size_t) s].state;
    return const_cast<float*>(base) + (p - state_);
}

// The buffers of every sequence were asked for in the same order with the same sizes (kv_alloc(), seq_alloc()).
void* Engine::seq_buf(int s, const void* p) const {
    const std::vector<Buf>& to = s == bound_ ? bufs_ : seqs_[(size_t) s].bufs;
    const auto* q = (const uint8_t*) p;
    for (size_t i = 0; i < bufs_.size(); ++i) {
        const Buf& b = bufs_[i];
#if defined(STRATA_GPU_METAL)
        const size_t all = b.capacity;
#else
        const size_t all = b.per ? (size_t) ((opt_.max_context + b.per - 1) / b.per) * b.bytes : b.bytes;
#endif
        const auto* at = (const uint8_t*) b.p;
        if (q >= at && q < at + all) {
#if defined(STRATA_GPU_METAL)
            if ((size_t) (q - at) >= to[i].capacity) throw std::logic_error("seq_buf: destination capacity");
#endif
            return (uint8_t*) to[i].p + (q - at);
        }
    }
    throw std::logic_error("seq_buf: not in a buffer of the sequence");
}

// The VRAM the attention caches of the sequences that are not bound hold.
size_t Engine::other_rows() const {
    size_t b = 0;
    for (const Seq& q : seqs_)
        for (const Kv& k : q.kv) b += k.mapped;
    return b;
}

// `bytes` more VRAM at the cache's end, for the experts it lacks that are used most (use per byte, as
// fill_expert_cache() chooses), side by side by layer.  VRAM the card does not give is not an error: the cache
// keeps what was mapped.  Returns the experts it took.  `later`: the follower uploads them while the answer is
// written (follow()), in place of a wait here: 57 ms for the 148 experts Gemma 4 lent a read's staging buffer.
int Engine::grow_cache(size_t bytes, bool later) {
    if (!vmm_ || !exp_) return 0;
    // As shrink_cache(): a frozen answer's cache does not change under it.
    if (freeze_experts_) return 0;
    later = later && n_swap_ > 0;
    settle_swaps();
    ck(cudaStreamSynchronize(cs(st_)), "the expert cache");
    if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "the expert cache");
    struct Cand {
        int il, e;
        double value;
    };
    std::vector<Cand> cands;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * n_expert_ + e;
            if (L.slot[(size_t) e] || (!coming_.empty() && coming_[i])) continue;
            const double used = (double) ((prior_.empty() ? 0 : prior_[i]) + use_[i]);
            cands.push_back({il, e, used / (double) L.slot_bytes});
        }
    }
    if (cands.empty()) return 0;
    try {
        vmm_map(arena_, std::min(arena_.mapped + bytes, arena_.reserved), kArenaPiece, "the expert cache");
    } catch (const std::runtime_error&) {
    }
    if (arena_.mapped < exp_at_ + kTail) return 0;
    zero_vram(exp_ + exp_at_, arena_.mapped - exp_at_);   // the new slots' tails
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.value != b.value) return a.value > b.value;
        return a.il != b.il ? a.il < b.il : a.e < b.e;
    });
    std::vector<Cand> taken;
    size_t room = arena_.mapped - kTail - exp_at_;
    if (bf16_card_any_) room = room > 256 ? room - 256 : 0;   // H1: a pad before the first BF16 slot (below)
    for (const Cand& c : cands) {
        const size_t n = layers_[(size_t) c.il].slot_bytes;
        if (n > room) continue;
        room -= n;
        taken.push_back(c);
    }
    // Place non-BF16 slots before BF16 slots (aligned once to 256 bytes before the contiguous BF16 block).
    std::sort(taken.begin(), taken.end(), [this](const Cand& a, const Cand& b) {
        const bool fa = layers_[(size_t) a.il].bf16_card, fb = layers_[(size_t) b.il].bf16_card;
        return fa != fb ? !fa : a.il != b.il ? a.il < b.il : a.e < b.e;
    });
    for (const Cand& c : taken) {
        Layer& L = layers_[(size_t) c.il];
        if (L.bf16_card) exp_at_ = (exp_at_ + 255) & ~(size_t) 255;
        uint8_t* s = exp_ + exp_at_;
        exp_at_ += L.slot_bytes;
        if (later) {
            refill_.push_back({c.il, c.e, s});
            coming_[(size_t) c.il * n_expert_ + c.e] = 1;
            continue;
        }
        const size_t e = (size_t) c.e;
        h2d(s, L.exp_gate + e * L.gu_stride, L.gu_bytes);
        if (L.u_bytes > 0) h2d(s + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
        h2d(s + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        L.slot[e] = s;
        ++cached_;
    }
    staged_il_ = -1;
    held_is_budget();
    return (int) taken.size();
}

// The slots grow_cache() left to the follower that it has not asked for yet, filled here: the cache is about to
// be cut or sized again, and an empty slot of it is lost to both.
void Engine::fill_now() {
    for (const Refill& r : refill_) {
        Layer& L = layers_[(size_t) r.il];
        const size_t e = (size_t) r.e;
        h2d(r.slot, L.exp_gate + e * L.gu_stride, L.gu_bytes);
        if (L.u_bytes > 0) h2d(r.slot + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
        h2d(r.slot + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
        L.slot[e] = r.slot;
        coming_[(size_t) r.il * n_expert_ + e] = 0;
        ++cached_;
    }
    refill_.clear();
}

// What a layer copies to the staging buffer ahead of its routing: the experts outside the cache, the most used
// first, as many as the buffer holds.  Worked out when the layer runs: the cache changes (follow()).
void Engine::plan_ahead(Layer& L, int il) {
    L.ahead.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) L.ahead.push_back(e);
    if (!prior_.empty()) {
        const int64_t* used = prior_.data() + (size_t) il * n_expert_;
        std::stable_sort(L.ahead.begin(), L.ahead.end(), [used](int32_t a, int32_t b) { return used[a] > used[b]; });
    }
    L.ahead.resize(std::min(L.ahead.size(), stage_bytes_ / (L.gu_step + L.d_bytes)));
}

// The follower: an asked-for expert goes from the mapped file to a pinned buffer, and from there to its slot.
// The file may have to be read for it, which is why this is not the engine's thread.  Two buffers take turns: an
// expert is copied into one while the other uploads, and the upload is the quicker of the two.  (A buffer for
// each of the 64 uploads that may be asked at once held 515 MiB of LFM2.5's RAM.)
void Engine::follow_loop() {
    cudaSetDevice(device_);   // a thread starts on card 0
    std::unique_lock<std::mutex> lk(swap_m_);
    for (int b = 0;; b = (b + 1) % kSwapPins) {
        Swap* s = nullptr;
        swap_cv_.wait(lk, [&] {
            for (int j = 0; j < n_swap_ && !s; ++j)
                if (swap_[(size_t) j].at.load() == Swap::kAsked) s = &swap_[(size_t) j];
            return swap_quit_ || s;
        });
        if (swap_quit_) return;
        // Under the RAM budget an expert comes from its pool_ slot, or else from the files: through the mapping its
        // pages stayed in the working set.  A copy from RAM is many times faster than a read: with every one read,
        // Qwen3.6's cache kept up with an answer after a 32K prompt so much more slowly that the CPU computed 14%
        // more experts.
        const int32_t from = s->from;
        const bool mapped = s->mapped;
        const int64_t takes = s->takes;
        lk.unlock();
        const Layer& L = layers_[(size_t) s->il];
        const size_t e = (size_t) s->e, gu = L.gu_bytes, gu2 = L.gu2();
        uint8_t* const h = swap_pin_[b];
        cudaError_t err = cudaEventSynchronize((cudaEvent_t) swap_pin_ev_[b]);   // h's last upload has left it
        if (err == cudaSuccess) {
            const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n) {
                if (mapped || !read_file(dst, src, n)) std::memcpy(dst, src, n);
            };
            if (from >= 0) {
                std::memcpy(h, pool_at((size_t) from), gu2 + L.d_bytes);
            } else {
                if (mapped && (willneed_mode() & 2)) {   // the three asked for at once, then copied
                    willneed(L.exp_gate + e * L.gu_stride, gu);
                    if (L.u_bytes > 0) willneed(L.exp_up + e * L.u_stride, L.u_bytes);
                    willneed(L.exp_down + e * L.d_bytes, L.d_bytes);
                }
                get(h, L.exp_gate + e * L.gu_stride, gu);
                if (L.u_bytes > 0) get(h + gu, L.exp_up + e * L.u_stride, L.u_bytes);
                get(h + gu2, L.exp_down + e * L.d_bytes, L.d_bytes);
            }
            err = cudaMemcpyAsync(s->slot, h, gu2 + L.d_bytes, cudaMemcpyHostToDevice, cs(swap_st_));
            if (takes >= 0) {
                // Its pages are copied: they go, and those of the expert that takes its place come, by the read
                // threads.  Here they held the uploads up while the cache was busiest, in the first answer.
                const Layer& T = layers_[(size_t) takes / (size_t) n_expert_];
                const int te = (int) (takes % n_expert_);
                std::vector<PoolJob> jobs;
                const auto as = [&](int32_t k) {
                    return [&jobs, k](const uint8_t* p, size_t n) { jobs.push_back({nullptr, p, n, k}); };
                };
                expert_bytes(L, (int) e, (int) e + 1, as(kDrop));
                expert_bytes(T, te, te + 1, as(kTouch));
                {
                    std::lock_guard<std::mutex> l(pool_m_);
                    pool_pages_.insert(pool_pages_.end(), jobs.begin(), jobs.end());
                    pool_n_.fetch_add((int) jobs.size(), std::memory_order_release);
                }
                pool_cv_.notify_all();
            }
        }
        if (err == cudaSuccess) err = cudaEventRecord(s->done, cs(swap_st_));
        if (err == cudaSuccess) err = cudaEventRecord((cudaEvent_t) swap_pin_ev_[b], cs(swap_st_));
        lk.lock();
        if (err != cudaSuccess) {
            swap_error_ = cudaGetErrorString(err);
            return;
        }
        s->at.store(Swap::kSent);
    }
}

// The cache follows what is written.  Called at the start of an eval, where nothing queued reads the cache, with
// the number of tokens the eval writes (0 for a prompt batch).  The experts whose upload has arrived get their
// slots.  Then, for written tokens, the experts used lately that the cache lacks start on their way, each to the
// slot of the cached expert of its size that was used least (among equals, the one the profile ranks last).
//
// A prompt batch neither counts nor moves anything.  What a prompt routes to says no more about the answer than
// the profile does, and moving the cache while the prompt was read cost 3% of the reading speed (measured).
void Engine::follow(int written) {
    {
        std::lock_guard<std::mutex> l(swap_m_);
        if (!swap_error_.empty()) throw std::runtime_error("expert upload: " + swap_error_);
    }
    // STRATA_FREEZE_EXPERTS: the split between the card's experts and the CPU's is the request's first token's
    // for the whole answer, so an arrival claims no slot and no trade is asked while one is being written.  A
    // frozen answer sees a cache that never changes, which makes it a function of the request alone.  The
    // uploads themselves go on: the followers fill their slots, and unfreeze_experts() lets the next request's
    // first token claim them.
    if (freeze_experts_) return;
    const size_t ne = (size_t) n_expert_;
    int n_free = 0;
    for (int j = 0; j < n_swap_; ++j) {
        Swap& s = swap_[(size_t) j];
        if (s.at.load() == Swap::kSent) {
            const cudaError_t arrived = cudaEventQuery(s.done);
            if (arrived == cudaErrorNotReady) continue;
            ck(arrived, "expert upload");
            layers_[(size_t) s.il].slot[(size_t) s.e] = s.slot;
            coming_[(size_t) s.il * ne + (size_t) s.e] = 0;
            if (s.from >= 0) {   // the card has it now: its pool_ slot is free for another
                const size_t v = (size_t) s.from;
                --pool_pin_[v];
                pool_sizes_[pool_size_of_[(size_t) s.il]].nprot -= pool_prot_[v];
                pool_prot_[v] = 0;
                pool_of_[(size_t) s.il * ne + (size_t) s.e] = -1;
                pool_who_[v] = -1;
                s.from = -1;
                // the expert the cache gave up for it, if it is still the CPU's and of the slot's size
                const int64_t g = s.gets;
                if (g >= 0 && pool_of_[(size_t) g] < 0 && !kept_[(size_t) g] &&
                    !layers_[(size_t) g / ne].slot[(size_t) g % ne] &&
                    pool_size_of_[(size_t) g / ne] == pool_size_of_[(size_t) s.il]) {
                    pool_who_[v] = g;
                    pool_of_[(size_t) g] = (int32_t) v;
                    pool_tick_[v] = pool_now_;
                    pool_queue(layers_[(size_t) g / ne], (size_t) g % ne, (int32_t) v, false);
                }
                s.gets = -1;
            }
            cached_ += s.adds;
            s.adds = false;
            s.at.store(Swap::kFree);
            ++stats_.swapped_experts;
            staged_il_ = -1;   // the staging buffer holds what was not cached
        }
        n_free += s.at.load() == Swap::kFree;
    }
    if (written <= 0) return;
    const float keep = std::exp2(-(float) written / (float) kSwapHalf);
    for (float& r : recent_) {
        if (r == 0.f) continue;
        r *= keep;
        if (r < 1e-6f) r = 0.f;   // flush subnormals to avoid x86 denormal stalls on 512-expert models
    }
    const auto from_pool = [&](Swap& s) {   // the slot follow_loop() copies s from, held until s arrives
        s.from = -1;
        if (!pool_) return;
        const int32_t v = pool_of_[(size_t) s.il * ne + (size_t) s.e];
        if (v < 0 || pool_state_[(size_t) v].load(std::memory_order_acquire) != 0) return;
        s.from = v;
        ++pool_pin_[(size_t) v];
    };
    // The empty slots grow_cache() left to the uploads go first.
    bool asked = false;
    for (int j = 0; j < n_swap_ && !refill_.empty(); ++j) {
        Swap& s = swap_[(size_t) j];
        if (s.at.load() != Swap::kFree) continue;
        const Refill r = refill_.back();
        refill_.pop_back();
        s.il = r.il;
        s.e = r.e;
        s.slot = r.slot;
        s.adds = true;
        from_pool(s);
        s.mapped = !pool_ || is_kept_warm((size_t) s.il * ne + (size_t) s.e);
        s.takes = -1;
        s.at.store(Swap::kAsked);
        asked = true;
        --n_free;
    }
    if (n_free == 0) {
        if (asked) {
            { std::lock_guard<std::mutex> l(swap_m_); }
            swap_cv_.notify_one();
        }
        return;
    }

    // One pass over the experts lists, for each slot size, the ones that may come in, the most used first, and
    // the cached ones that may go, the least used first: as many of each as uploads are free, which is all the
    // pairs below can take.  A pass for every upload was 0.6 ms of a window of GLM 5.3 Flash's.
    const size_t most = (size_t) n_free;
    in_.assign((size_t) n_trade_ * most, Pick{});
    out_.assign((size_t) n_trade_ * most, Pick{});
    // p to its place in a list, whose last one drops out; equals stay in the order they came
    const auto put = [most](Pick* list, const Pick& p, bool (*before)(const Pick&, const Pick&)) {
        if (list[most - 1].il >= 0 && !before(p, list[most - 1])) return;
        size_t at = most - 1;
        for (; at > 0 && (list[at - 1].il < 0 || before(p, list[at - 1])); --at) list[at] = list[at - 1];
        list[at] = p;
    };
    const auto more = [](const Pick& a, const Pick& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.prior > b.prior;
    };
    const auto less = [](const Pick& a, const Pick& b) {
        return a.recent != b.recent ? a.recent < b.recent : a.prior < b.prior;
    };
    // When most MoE layers are 100% cached, protect those fully-cached layers from losing their first slot during
    // decode swaps (swaps still trade freely among partially-cached layers of the same trade size).
    int n_moe_phys = 0, n_full_phys = 0;
    std::vector<uint8_t> phys_full(layers_.size(), 0);
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0 || L.slot.empty()) continue;
        ++n_moe_phys;
        bool all_c = true;
        for (int e = 0; e < n_expert_; ++e)
            if (!L.slot[(size_t) e]) { all_c = false; break; }
        if (all_c) {
            phys_full[(size_t) il] = 1;
            ++n_full_phys;
        }
    }
    // Match mostly_card_ready() (>= 75% full layers): only protect full layers from donating cold slots when
    // enough layers are 100% resident to bypass halves_ and unlock moe_card().
    const bool keep_full_layers = n_moe_phys > 0 && n_full_phys * 4 >= n_moe_phys * 3;
    const float swap_min = prior_.empty() ? 0.9f : kSwapMin;
    for (int il = 0; il < (int) layers_.size(); ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.trade < 0) continue;
        Pick* in = in_.data() + (size_t) L.trade * most;
        Pick* out = out_.data() + (size_t) L.trade * most;
        const bool protect = keep_full_layers && phys_full[(size_t) il] != 0;
        for (int e = 0; e < n_expert_; ++e) {
            const size_t i = (size_t) il * ne + (size_t) e;
            const float r = recent_[i];
            const int64_t p = prior_.empty() ? 0 : prior_[i];
            if (L.slot[(size_t) e]) {
                if (!protect) put(out, {il, e, r, p}, less);
            } else if (r >= swap_min && !coming_[i]) {
                put(in, {il, e, r, p}, more);
            }
        }
    }

    // An upload goes to the size whose next pair gains most.  A cached expert that has given its slot is no
    // candidate to come in: it was used no more than the cached ones left.
    trade_at_.assign((size_t) n_trade_, 0);
    for (; n_free > 0; --n_free) {
        int best = -1;
        float gain = 0.f;
        for (int c = 0; c < n_trade_; ++c) {
            const size_t k = (size_t) c * most + trade_at_[(size_t) c];
            const Pick& in = in_[k];
            const Pick& out = out_[k];
            if (in.il < 0 || out.il < 0 || in.recent < 2.f * out.recent + swap_min) continue;
            if (best < 0 || in.recent - out.recent > gain) {
                best = c;
                gain = in.recent - out.recent;
            }
        }
        if (best < 0) break;

        const size_t k = (size_t) best * most + trade_at_[(size_t) best]++;
        const Pick in = in_[k], out = out_[k];
        Swap* s = nullptr;
        for (int j = 0; j < n_swap_ && !s; ++j)
            if (swap_[(size_t) j].at.load() == Swap::kFree) s = &swap_[(size_t) j];
        uint8_t*& given = layers_[(size_t) out.il].slot[(size_t) out.e];
        s->il = in.il;
        s->e = in.e;
        s->slot = given;
        given = nullptr;
        staged_il_ = -1;
        coming_[(size_t) in.il * ne + (size_t) in.e] = 1;
        from_pool(*s);
        // Under the RAM budget the expert the cache gives up is the CPU's from now on.  The one that comes in leaves
        // kept_, and the one that goes out takes its place there, of the same size: the follower drops the first
        // one's pages once it has copied them and reads the other's in.  Left out of kept_ and the slots, an expert
        // the cache gave up was read from the files by the call that met it: the first answer after the load missed
        // 194 experts with every other one in RAM.
        const size_t xi = (size_t) in.il * ne + (size_t) in.e, xo = (size_t) out.il * ne + (size_t) out.e;
        s->mapped = !pool_ || is_kept_warm(xi);
        s->takes = -1;
        s->gets = -1;
        // One that comes from a slot leaves it to the outgoing one, read into it once the upload has arrived.  With
        // only kept_ handed over, the experts the cache gave up for slotted ones were 28% of a short chat's misses
        // after a 32K prompt on lab-pro6000.
        if (pool_ && s->from >= 0 && !kept_[xo]) s->gets = (int64_t) xo;
        if (pool_ && kept_[xi]) {
            kept_[xi] = 0;
            kept_[xo] = 1;
            if (kept_warm_) {
                kept_warm_[xi].store(0, std::memory_order_release);
                kept_warm_[xo].store(0, std::memory_order_release);
            }
            s->takes = (int64_t) xo;
        }
        s->at.store(Swap::kAsked);
        asked = true;
    }
    if (asked) {
        { std::lock_guard<std::mutex> l(swap_m_); }
        swap_cv_.notify_one();
    }
}

// Pro-Strata's tight memory (tight.hpp), decided before anything is loaded: it keeps the draft block off the card,
// so it is worked out from the file and the card's free VRAM, not from the load.  Then the defaults left open
// (Options::prompt_batch 0, Options::expert_swaps below 0) are settled.  What the command line gave stays as given.
void Engine::settle_tight() {
    TightIn in;
    in.mode = opt_.tight;
    in.split = split_;
    TightPlan plan;
    if (opt_.tight < 0 && !opt_.gpu_experts) {
        plan = {false, "the experts stay on the CPU (--no-gpu-experts)"};
    } else {
        if (opt_.tight < 0 && !split_) {
            int dev = 0;
            cudaDeviceProp p{};
            if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
                in.integrated = p.integrated != 0;
            } else {
                (void) cudaGetLastError();
                in.integrated = true;   // not known: auto leaves it off, as for an APU
            }
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                free_b = total_b = 0;
            }
            size_t experts = 0, embd = 0;
            bool head = false;
            gg_->each([&](const TensorInfo& t) {
                if (t.name.find("_exps.") != std::string::npos) experts += gg_->payload(t);
                else if (t.name == "token_embd.weight") embd = gg_->payload(t);
                else if (t.name == "output.weight") head = true;
            });
            const size_t files = gg_->bytes(), ram = ram_available();
            in.card_free = free_b;
            in.reserve = size_t(opt_.vram_reserve_mib >= 0 ? std::max(opt_.vram_reserve_mib, 256) :
                                default_reserve_mib(total_b, ram > 0 && files + (5ULL << 30) > ram)) << 20;
            in.experts = experts;
            // The token table stays in the file; a file without an output matrix has the card hold it as one.
            const size_t rest = files > experts + embd ? files - experts - embd : 0;
            in.other = rest + (head ? 0 : embd);
            // A 1,024-token prompt batch's scratch, about 1.4 MiB a token, and a short context's attention caches.
            in.rows = size_t(1024) * (size_t(14) << 20) / 10 + (size_t(256) << 20);
            in.ram = free_b ? ram : 0;   // the card's VRAM not known: auto leaves it off
        }
        plan = plan_tight(in);
        if (opt_.tight < 0 && plan.on && in.card_free >= (size_t(12) << 30) && in.ram >= (size_t(16) << 30)) {
            const MetaValue* arch = gg_->get("general.architecture");
            if (arch && arch->type == MetaType::STRING && arch->s == "nemochonk") {
                plan = {false, "nemochonk on >=12 GiB VRAM + >=16 GiB RAM (round-major + MTP + swaps faster than tight)"};
            }
        }
    }
    tight_ = plan.on;
    tight_why_ = plan.why;
    if (opt_.prompt_batch == 0) opt_.prompt_batch = tight_ ? kTightPromptBatch : 1024;
    if (opt_.expert_swaps < 0) opt_.expert_swaps = tight_ ? 0 : 64;
    if (!tight_) return;
    if (opt_.window == 0) opt_.window = 1;
    if (opt_.stage_mib == 0) opt_.stage_mib = kTightStageMib;
    if (opt_.stage_read_mib < 0) opt_.stage_read_mib = 0;
    std::fprintf(stderr, "strata-poly: tight memory (%s): guesses %s, %d expert swaps while an answer is written, a "
                         "%d-token prompt batch through a %d MiB staging buffer, and the experts outside VRAM all "
                         "mapped when they fit in free RAM with %.1f GiB to spare, else %.1f GiB of RAM left free "
                         "beside the ones held; options given stay as given, and --tight off keeps the defaults%s\n",
                 tight_why_.c_str(), opt_.window == 1 ? "off" : "on", opt_.expert_swaps, opt_.prompt_batch,
                 opt_.stage_mib, (double) kTightMapMargin / (1 << 30), (double) kTightBudgetHeadroom / (1 << 30),
                 opt_.expert_swaps == 0 ? ". The experts in VRAM stay the ones the load chose: an --expert-profile "
                                          "from earlier runs makes those the most used" : "");
}

void Engine::load(const Options& o) {
#if defined(STRATA_GPU_METAL)
    gpu::metal::set_optimize(o.metal_optimize);
    gpu::metal::set_scoped_residency(o.metal_balanced);
#endif
    opt_ = o;
    asked_reserve_mib_ = o.vram_reserve_mib;
    if (opt_.max_context < 16) throw std::runtime_error("the context must be at least 16 tokens");
    if (opt_.prompt_batch < 0 || opt_.prompt_batch > 4096)   // 0: the default, settled below
        throw std::runtime_error("a prompt batch is 1 to 4096 tokens");
    if (opt_.tight < -1 || opt_.tight > 1) throw std::runtime_error("--tight takes auto, on or off");
    if (opt_.stage_mib < 0) throw std::runtime_error("the staging buffer must be at least 1 MiB (0: the default)");
    if (opt_.stage_ahead < 0) throw std::runtime_error("the batch size to stage ahead from cannot be negative");
    if (opt_.stage_rows < 1 || opt_.stage_rows > kStageRows)
        throw std::runtime_error("--stage-rows takes 1 to " + std::to_string(kStageRows));
    if (opt_.expert_swaps > 64)   // below 0: the default, settled below
        throw std::runtime_error("0 to 64 experts can be on their way into the cache at a time");
    if (opt_.window < 0 || opt_.window > 8)
        throw std::runtime_error("a window is 1 to 8 tokens, or 0 for the model's own");
    if (opt_.lock_experts && (opt_.ram_experts_mib >= 0 || opt_.resident_budget_gib > 0.0))
        throw std::runtime_error("--lock-experts locks every expert outside VRAM in RAM, so it does not go with "
                                 "--ram-experts-mib or --resident-budget-gib");
    if (opt_.tail_skip < 0) throw std::runtime_error("--tail-skip (STRATA_ROUTE_TAIL_SKIP) cannot be negative");
    if (!(opt_.skip_weight >= 0.f && opt_.skip_weight < 1.f))
        throw std::runtime_error("--skip-weight is a share of a token's experts' weight: 0 (off) up to below 1");
    if (!(opt_.cache_bias >= 0.f && opt_.cache_bias <= 16.f))
        throw std::runtime_error("--cache-bias is added to a router score: 0 (off) up to 16");
    const char* stream_stage = std::getenv("STRATA_POLY_STREAM_STAGE");
    const bool requested_stream_stage = stream_stage && std::atoi(stream_stage) == 1;
    stream_stage_ = requested_stream_stage && stage_copy_streaming_available();
    if (requested_stream_stage)
        std::fprintf(stderr, "strata-poly: STRATA_POLY_STREAM_STAGE: %s\n",
                     stream_stage_ ? "streaming CPU stores for expert staging" : "unsupported CPU build; stock copies");
    gg_ = std::make_unique<Shards>(opt_.model);
    settle_tight();
    if (opt_.dump || std::min(opt_.prompt_batch, opt_.max_context) == 1) opt_.window = 1;
    if (!opt_.draft_model.empty() && opt_.draft && opt_.window != 1) dg_ = std::make_unique<Shards>(opt_.draft_model);
#if defined(STRATA_GPU_METAL)
    if (opt_.kv_format == KvFmt::kAuto) {
        const MetaValue* arch = gg_->get("general.architecture");
        const MetaValue* heads = gg_->get("qwen35moe.attention.head_count_kv");
        const MetaValue* key = gg_->get("qwen35moe.attention.key_length");
        const MetaValue* value = gg_->get("qwen35moe.attention.value_length");
        // The Q8 attention kernels store a scale for each 32 values within each head.
        opt_.kv_format = arch && arch->s == "qwen35moe" && heads && heads->u > 0 &&
                         key && key->u > 0 && key->u % 32 == 0 && value && value->u == key->u
                             ? KvFmt::kQ8_0 : KvFmt::kFp16;
    }
#endif
    load_geometry();
#if defined(STRATA_GPU_METAL)
    std::fprintf(stderr, "strata-poly: Metal optimize=%s memory=%s kv=%s\n",
                 opt_.metal_optimize ? "on" : "off", opt_.metal_balanced ? "balanced" : "legacy",
                 opt_.kv_format == KvFmt::kQ8_0 ? "q8_0" : "fp16");
#endif
    if (block_ != dg_.get()) dg_.reset();
    hi_ = end_ < 0 ? n_layer_ : end_;

    // STRATA_POLY_STAGED_TILES=8,16,32: a prompt batch's staged experts go to llama.cpp's MMQ in size classes, the
    // experts of up to 8 rows in one launch, up to 16 in the next, up to 32 in the next, the rest in the last.  One
    // launch takes its tile width from its largest expert, and a tile computes that many columns whatever rows
    // are in them: with the median staged expert at 15 rows, a 64-column tile is 43% full.  The numbers are
    // ascending row counts.  The results are one launch's to the bit, except where llama.cpp's MMQ uses stream-k
    // (Mmq::split_exact()), which adds a row's partial sums in an order set by the launch's tile count.
    if (const char* v = std::getenv("STRATA_POLY_STAGED_TILES"); v && *v) {
        std::vector<int> t;
        bool ok = true;
        for (const char* p = v; *p && ok;) {
            char* end = nullptr;
            const long x = std::strtol(p, &end, 10);
            ok = end != p && x > 0 && x < 100000 && (t.empty() || x > t.back()) && (*end == ',' || !*end) &&
                 (int) t.size() < kMaxStagedTiles - 1;
            t.push_back((int) x);
            p = *end ? end + 1 : end;
        }
        if (ok) {
            staged_tiles_ = t;
        } else {
            std::fprintf(stderr, "strata-poly: STRATA_POLY_STAGED_TILES=%s is not ascending row counts a comma apart: "
                                 "ignored\n", v);
        }
    }
    // STRATA_FREEZE_EXPERTS=1: an answer's experts are the cache's as it was at the request's first token.  The
    // split between the card's experts and the CPU's (moe()) decides a layer's sums to the last bit - the two
    // paths add in different orders - so a greedy answer is a function of the request alone only while the split
    // is.  A freeze holds it still from the request's first token to its last: the followers' uploads are still
    // made and still arrive, but their slots are claimed only between requests, where nothing reads the cache.
    // What it costs: an expert the answer keeps using but that arrived after its first token is computed on the
    // CPU instead (the cache holds it, but the split is the first token's).  What it buys: greedy answers that
    // repeat bit for bit, which is what a test, a benchmark of quality or a comparison with another engine needs.
    freeze_experts_ = freeze_experts_asked_ = std::getenv("STRATA_FREEZE_EXPERTS") != nullptr;
    if (freeze_experts_)
        std::fprintf(stderr, "strata-poly: the experts' split is frozen for the engine's whole run "
                             "(STRATA_FREEZE_EXPERTS): greedy answers are a function of the request alone, "
                             "and the only cache change after load is the serve VRAM resize\n");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "cudaStreamCreate");
    st_ = st;
    for (void*& row : ev_row_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        row = ev;
    }
    ev_ = ev_row_[0];
    blas_ = blas_create(st_);
    // The card maps VRAM onto reserved addresses a piece at a time: the attention caches grow with the sequence,
    // and the expert cache has what a short one leaves (cover()).  With --kv-whole the attention caches are one
    // allocation each (kv_alloc()) and the expert cache still gives VRAM to other programs and takes it back
    // (mind_vram()): refilled in one allocation instead, it only ever got smaller.
    ck(cudaGetDevice(&device_), "cudaGetDevice");
    CUdevice dev = 0;
    int vmm = 0;
    if (cuDeviceGet(&dev, device_) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) == CUDA_SUCCESS && vmm) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;
        vmm_ = cuMemGetAllocationGranularity(&grain_, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS &&
               grain_ > 0;
    }
    pool_on_ = opt_.vram_pool && vmm_ && opt_.kv_grow && !split_;
    if (opt_.vram_pool && !pool_on_)
        std::fprintf(stderr, "strata-poly: --vram-pool needs VMM, growing attention caches and one card: off\n");
    if (pool_on_) pg_ = up_to(size_t(2) << 20, grain_);

    // the token table stays in the file, a row a token, and embed() reads a row in whatever type it has
    const TensorInfo* te = gg_->find("token_embd.weight");
    const ggml_type_traits* tt = te ? ggml_get_type_traits((ggml_type) te->type) : nullptr;
    if (!te || te->shape.size() != 2 || (int64_t) te->shape[0] != n_embd_ || (int64_t) te->shape[1] != n_vocab_ ||
        !tt || tt->blck_size <= 0 || n_embd_ % tt->blck_size != 0 || (te->type != kTypeF32 && !tt->to_float))
        throw std::runtime_error("token_embd.weight must be [" + std::to_string(n_embd_) + ", " +
                                 std::to_string(n_vocab_) + "] in a type ggml converts to floats, it is " +
                                 (te ? shape_of(*te) : "missing"));
    tok_row_ = gg_->payload(*te) / (size_t) n_vocab_;
    tok_type_ = te->type;
    tok_embd_ = gg_->data(*te);

    // twice: the first pass adds up the arena, the second fills it
    for (int pass = 0; pass < 2; ++pass) {
        const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
        layers_.assign((size_t) n_all, Layer{});
        n_moe_ = 0;
        n_owned_moe_ = 0;
        dense_at_ = 0;
        begin_pass();
        for (int il = 0; il < n_all; ++il)
            if (runs(il)) load_layer(il);
        if (hi_ == n_layer_) {
            const TensorInfo* norm = gg_->find("output_norm.weight");
            if (const Names* a = norm ? nullptr : tensor_alias("output_norm.weight"))
                for (const char* other : a->other)
                    if (other && !norm) norm = gg_->find(other);
            out_norm_ = upload(norm, "output_norm.weight", n_embd_, 1, kF32);
            // a file without an output matrix ties the output to the token table; output_ is only multiplied for
            // 1..max_window() rows, never a prompt batch, so do not let it bloat wf_ (1.85 GiB on Inkling 2 Mini).
            const TensorInfo* head = gg_->find("output.weight");
            const size_t keep_bf16 = bf16_max_;
            output_ = upload(head ? head : gg_->find("token_embd.weight"), "output.weight", n_embd_, n_vocab_,
                             kAnyMat);
            bf16_max_ = keep_bf16;
        }
        if (draft_) load_drafter();
        if (pass == 0) {
            dense_bytes_ = dense_at_;
            dense_ = (uint8_t*) dmalloc(dense_bytes_ + 256, "the dense weights");
            zero_vram(dense_, dense_bytes_ + 256);   // between the tensors: kTail
        }
    }

    // A guess needs the recurrent layers' state as it was before it.  Where that is a copy in VRAM for every
    // guess of a window, a window is four tokens: the copies come out of what the experts would have.  A model
    // without such layers pays nothing for a longer one, and one whose layers leave the state after a few of a
    // window's tokens (snaps_spread()) no more than for four.  A repeat of the conversation can fill a window
    // of eight.  The layers are counted by now.
    if (opt_.window == 0) opt_.window = recurrent_floats() == 0 || snaps_spread() ? 8 : 4;
    opt_.window = std::min({opt_.window, opt_.prompt_batch, opt_.max_context});
    // A model that guesses its own block runs every layer for it, so on one card.  Off unless STRATA_BLOCK_GUESS=1:
    // a call of a few tokens costs about as much more as it has tokens, each with experts of its own, and the block is
    // one more such call a round.  With every expert on an RTX PRO 6000 Clover wrote 157 tokens/s after a 30K prompt
    // with its blocks and 204 without, and the policy asked for few (docs/BACKENDS.md).
    const char* bg = std::getenv("STRATA_BLOCK_GUESS");
    block_guess_ = bg && std::atoi(bg) == 1 && !draft_ && opt_.draft && opt_.window > 1 && block_mask() >= 0 &&
                   !split_;
    if (block_guess_) std::fprintf(stderr, "strata-poly: STRATA_BLOCK_GUESS: the model guesses its own blocks\n");
    alloc();
    if (!opt_.profile.empty()) {
        bool loaded = false;
        std::string err;
        if (!read_expert_profile_any(opt_.profile, (int) layers_.size(), n_expert_, prior_, prior_binary_, loaded, err))
            throw std::runtime_error(err);
        if (loaded && prior_binary_)
            std::fprintf(stderr, "strata-poly: loaded binary STRP profile %s (%dx%d)\n",
                         opt_.profile.c_str(), (int) layers_.size(), n_expert_);
    }
    fill_expert_cache();
    ensure_stage();
    // The weights and the expert cache are written on st_ now (h2d(), zero_vram()): the load is not over until
    // those are done, so that everything after it - a read of what the cache holds, the first request's cover()
    // mapping the attention caches - finds what it expects.
    ck(cudaStreamSynchronize(cs(st_)), "the load");
    // The card has the dense weights and cached experts now, and the CPU does not read them again.  Releasing their
    // mapped file pages from this process's working set before ram_available() runs below restores Windows ullAvailPhys
    // (otherwise gigabytes of just-uploaded cached experts stay in the working set and trigger false RAM-budget /
    // unbuffered-disk fallbacks even when all uncached experts fit comfortably in RAM).
    for (const auto& [p, n] : uploaded_) drop_pages(p, n);
    uploaded_ = {};
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (L.moe && owns_experts(il))
            expert_runs(L, n_expert_, [&](int e) { return L.slot[(size_t) e] != nullptr; }, drop_pages);
    }
    // A card of a split that has less free beside its layers than the reserve it keeps by default runs out of VRAM
    // in a later request, where one card alone can do nothing else.  It may be that another program held VRAM when
    // the split was made.  A larger reserve asked for (--vram-reserve-mib) only leaves the card without experts.
    if (split_ && !exp_) {
        size_t free_b = 0, total_b = 0;
        ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
        const int need = default_reserve_mib(total_b, ram_tight_);
        if (free_b <= (size_t(need) << 20))
            throw std::runtime_error("layers " + std::to_string(lo_) + " to " + std::to_string(hi_ - 1) + " leave " +
                                     std::to_string(free_b >> 20) + " MiB of VRAM free, less than the " +
                                     std::to_string(need) + " MiB the card needs beside them: give it fewer layers "
                                     "(--layer-split), or free VRAM another program holds");
    }
    // A card that holds every expert has VRAM to spare, and the attention caches take the whole context's rows
    // there now when they fit: VRAM left free is what another program takes, and the caches would then grow out of
    // the expert cache (cover()), which does not get it back when that program ends.  A piece of the expert cache
    // (kArenaPiece) is the margin, so that cover() cuts nothing.
    if (!kv_.empty() && all_cached()) {
        size_t more = 0;
        for (const Kv& k : kv_) more += k.reserved - k.mapped;
        for (const Seq& q : seqs_)
            for (const Kv& k : q.kv) more += k.reserved - k.mapped;
        if ((int64_t) ((more + kArenaPiece) >> 20) + reserve_mib_ <= vram_free_mib()) {
            for (int s = sequences() - 1; s >= 0; --s) {   // ends with the first one bound
                if (s != bound_) {
                    park_bound();
                    take_bound(s);
                }
                cover(opt_.max_context);
            }
        }
    }
    const int threads = opt_.threads > 0 ? opt_.threads : default_threads();
    mind_memory();
    // the routed experts in the mapped files, and of them the ones the CPU reads through the mapping: those the
    // card does not have, as many as Options::ram_experts_mib keeps
    std::vector<std::pair<const uint8_t*, size_t>> spans, cpu;
    const auto to = [](auto& v) { return [&v](const uint8_t* p, size_t n) { v.emplace_back(p, n); }; };
    outside_bytes_ = 0;
    for (const Layer& L : layers_)
        if (L.moe && owns_experts((size_t) (&L - layers_.data())))
            expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e]; },
                        [&](const uint8_t*, size_t n) { outside_bytes_ += n; });
    // Options::ram_experts_mib below -1, the default: every expert outside VRAM in RAM when they fit in what is free,
    // with kRamHeadroom left for the rest of the process; else a budget of what is free less that.  Through the
    // mapping, experts that do not fit are read back a fault at a time: on the lab's machine held to 12 GB, Qwen3.6
    // UD-Q3_K_M wrote 51, 73 and 99 tokens/s (a chat, after a 24,000-token prompt, a chat again) with every expert
    // mapped and 61, 88 and 120 with a budget of 6 GiB.
    // Pro-Strata: the rule is ram_budget_mib() (tight.hpp): upstream's with its 4 GiB, or under tight memory all
    // mapped with 0.5 GiB to spare, else a budget with 2 GiB left free.
    // Pro-Strata (Phase 1 convergence): --resident-budget-gib (PROMPIT's RAM CACHE lever) overrides the default rule
    // above, clamped to available RAM less headroom.  0 disables the RAM pool and automatic unbuffered prompt reads;
    // a positive budget clamped to 0 (e.g. Steam Deck shared memory) skips pool_ while keeping unbuffered prompt reads.
    bool resident_zero_budget = false;
    if (opt_.resident_budget_gib == 0.0) {
        opt_.ram_experts_mib = -1;
    } else if (opt_.resident_budget_gib > 0.0) {
        const size_t avail = ram_available();
        const int64_t clamped = clamp_resident_budget_mib(opt_.resident_budget_gib, avail, tight_);
        if (clamped == 0) {
            opt_.ram_experts_mib = -1;
            resident_zero_budget = true;
            std::fprintf(stderr, "strata-poly: --resident-budget-gib %.2f clamped to 0 MiB (%.1f GiB RAM free): "
                                 "no RAM expert pool\n", opt_.resident_budget_gib, (double) avail / (1 << 30));
        } else {
            opt_.ram_experts_mib = clamped;
            const int64_t asked_mib = (int64_t) (opt_.resident_budget_gib * 1024.0);
            if (clamped < asked_mib)
                std::fprintf(stderr, "strata-poly: --resident-budget-gib %.2f clamped to %lld MiB (%.1f GiB RAM free)\n",
                             opt_.resident_budget_gib, (long long) clamped, (double) avail / (1 << 30));
        }
    }
    if (opt_.ram_experts_mib < -1) {
        const size_t avail = ram_available();
        opt_.ram_experts_mib = ram_budget_mib(outside_bytes_, avail, tight_, opt_.lock_experts);
        // When the auto budget (e.g. the 1024 MiB floor) already holds every expert outside VRAM, mapping them all
        // avoids allocating a redundant private pool_ heap, 8 worker threads, and per-layer GPU ahead syncs.
        if (opt_.ram_experts_mib >= 0 && outside_bytes_ <= ((size_t) opt_.ram_experts_mib << 20))
            opt_.ram_experts_mib = -1;
        if (opt_.ram_experts_mib >= 0)
            std::fprintf(stderr, "strata-poly: %.1f GiB of RAM free for %.1f GiB of experts outside VRAM: they do not fit "
                                 "with %.1f GiB to spare, so the ones used most stay in RAM, %.1f GiB left free "
                                 "(--ram-experts-mib -1 maps them all)\n",
                         (double) avail / (1 << 30), (double) outside_bytes_ / (1 << 30),
                         (double) (tight_ ? kTightMapMargin : kRamHeadroom) / (1 << 30),
                         (double) (tight_ ? kTightBudgetHeadroom : kRamHeadroom) / (1 << 30));
    }
    if (opt_.ram_experts_mib >= 0) {
        // each size of slot takes the share of the budget its experts outside VRAM have of all of those
        pool_size_of_.assign(layers_.size(), 0);
        std::vector<size_t> outside;   // by size
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe || !owns_experts(il)) continue;
            const size_t b = (L.gu2() + L.d_bytes + 63) / 64 * 64;
            size_t c = 0;
            while (c < pool_sizes_.size() && pool_sizes_[c].bytes != b) ++c;
            if (c == pool_sizes_.size()) {
                pool_sizes_.push_back({b, 0, 0, 0, 0, 0, 0});
                outside.push_back(0);
            }
            pool_size_of_[il] = (uint8_t) c;
            for (int e = 0; e < n_expert_; ++e) outside[c] += L.slot[(size_t) e] ? 0 : b;
        }
#if defined(_WIN32)
        // On Windows with no_gate_ (NemoChonk), allocate the full RAM budget to private heap pool_ (kept_ = 0):
        // private heap cannot be evicted by Windows NTFS Cache Manager during buffered prompt reads, eliminates
        // rekeep() 4 KiB mmap hard page-fault storms, and lets prefill warm ~18 GiB of experts at zero extra I/O!
        const size_t want = no_gate_ ? ((size_t) opt_.ram_experts_mib << 20)
                                     : (((size_t) opt_.ram_experts_mib << 20) / 4);
#else
        const size_t want = ((size_t) opt_.ram_experts_mib << 20) / 4;   // a quarter of the budget; kept_ has the rest
#endif
        size_t all = 0, slots = 0;
        for (size_t b : outside) all += b;
        for (size_t c = 0; c < pool_sizes_.size(); ++c) {
            // a call's experts are of one layer, so one size; one that finds every slot of its size held by this
            // call and the next goes through the mapping (pool_take())
            PoolSize& z = pool_sizes_[c];
            const double part = all ? (double) outside[c] / (double) all : 0.0;
            z.n = std::max<size_t>((size_t) ((double) want * part) / z.bytes, 64);
            const size_t turn = std::min(z.n, (size_t) 2 * kCpuRows * kMaxUsed);   // a call's and the next one's
            z.prot_max = z.n - std::max(turn, z.n / 4);
            z.first = slots;
            z.at = pool_bytes_;
            slots += z.n;
            pool_bytes_ += z.n * z.bytes;
        }
        pool_.reset(new uint8_t[pool_bytes_]);
        pool_of_.assign(layers_.size() * (size_t) n_expert_, -1);
        pool_who_.assign(slots, -1);
        pool_tick_.assign(slots, 0);
        pool_ref_.assign(slots, 0);
        pool_prot_.assign(slots, 0);
        pool_pin_.assign(slots, 0);
        prompt_use_.assign(layers_.size() * (size_t) n_expert_, 0.f);
        pool_pending_.reset(new std::atomic<int>[slots]);
        pool_failed_.reset(new std::atomic<uint8_t>[slots]);
        for (size_t v = 0; v < slots; ++v) pool_pending_[v].store(0), pool_failed_[v].store(0);
        // 8: on the laptop 4 left a call waiting for its reads 8% longer; 12 were no better than 8
        for (int t = 0; t < 8; ++t) pool_threads_.emplace_back([this] { pool_loop(); });
        pool_state_.reset(new std::atomic<uint8_t>[slots]);
        for (size_t s = 0; s < slots; ++s) pool_state_[s].store(0);
        // the next layer's top max(8, n_used_): covers all routed experts up to 16.
        // For latent shortcut no_gate_ architectures (NemoChonk), pre-attention shortcut_ has moderate cross-layer
        // routing correlation across 512 experts: prefetch only the top 6 highest-confidence experts to hide disk
        // misses without flooding pool_threads_ or evicting warm trial slots (override with STRATA_POOL_AHEAD=0..24).
        static const int env_ahead = [] {
            const char* v = std::getenv("STRATA_POOL_AHEAD");
            if (!v || !*v) return -1;
            return std::atoi(v);
        }();
        prefetch_k_ = env_ahead >= 0 ? std::clamp(env_ahead, 0, 24)
                                     : (no_gate_ ? 6 : std::clamp(std::max(8, n_used_), 8, 16));
        if (prefetch_k_ > 0) {
            const size_t part = 16 * (size_t) n_expert_;   // a part's rows: up to 16
            ahead_dev_ = (float*) dmalloc(8 * part * sizeof(float), "scratch");
            h_ahead_ = (float*) hmalloc(8 * part * sizeof(float), "pinned memory");
        }
    }
    const std::vector<uint8_t> keep = ram_keep();
    if (opt_.ram_experts_mib >= 0) {
        kept_ = keep;
        if (const char* kw = std::getenv("STRATA_KEPT_WARM"); kw && kw[0] == '1') {
            kept_warm_.reset(new std::atomic<uint8_t>[kept_.size()]);
            for (size_t i = 0; i < kept_.size(); ++i) kept_warm_[i].store(0, std::memory_order_relaxed);
        }
    }
    for (const Shards* sh : {gg_.get(), dg_.get()}) {
        if (!sh) continue;
        const auto v = sh->views();
        for (size_t i = 0; i < v.size(); ++i)
            if (v[i].first) views_.push_back({v[i].first, v[i].second, sh->paths()[i]});
    }
    // Pro-Strata (Phase 1 convergence): coalesced unbuffered prompt expert reads (STRATA_PROMPT_DIRECT) when experts
    // genuinely spill past available RAM (outside_bytes_ + 1 GiB > ram_available()).
    const char* pd_env = std::getenv("STRATA_PROMPT_DIRECT");
    const bool pd_set = pd_env != nullptr && pd_env[0] != '\0';
    const size_t avail_for_pd = ram_available();
    const bool spills_disk = avail_for_pd > 0 && outside_bytes_ + (size_t(1) << 30) > avail_for_pd;
#if defined(_WIN32)
    // On Windows with explicit heap pool_ (no_gate_), hot decode experts live in private heap memory (cannot be
    // evicted by Windows page cache), so buffered reads avoid double-copy scatter overhead and leverage free Standby RAM.
    const bool win_pool_buffered = no_gate_ && pool_ != nullptr && !resident_zero_budget;
#else
    const bool win_pool_buffered = false;
#endif
    const bool pd_want = pd_set ? (std::atoi(pd_env) != 0)
                                : (!win_pool_buffered && spills_disk && (opt_.ram_experts_mib >= 0 || resident_zero_budget));
    if (pd_want && !views_.empty()) {
        std::vector<std::string> paths;
        paths.reserve(views_.size());
        for (const FileView& fv : views_) paths.push_back(fv.path);
        std::string why;
        if (direct_reader_.open(paths, why)) {
            prompt_direct_ = true;
            std::fprintf(stderr, "strata-poly: unbuffered prompt reads on (%s%s)\n",
                         why.c_str(), pd_set ? ", STRATA_PROMPT_DIRECT" : "");
        } else {
            std::fprintf(stderr, "strata-poly: unbuffered prompt reads unavailable (%s): using buffered reads\n",
                         why.c_str());
        }
    }
    // Pause background mapper_ during active inference only when experts spill to SSD (tight/disk-spilling configs),
    // never when the OS file cache can hold them and sequential read_cached warming prevents cold page-fault cliffs.
    if (const char* mp_env = std::getenv("STRATA_MAPPER_PAUSE"); mp_env && mp_env[0] != '\0')
        mapper_pause_on_ = std::atoi(mp_env) != 0;
    else
        mapper_pause_on_ = prompt_direct_ || tight_ || spills_disk;
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe || !owns_experts(il)) continue;
        expert_bytes(L, 0, n_expert_, to(spans));
        const uint8_t* k = keep.data() + il * (size_t) n_expert_;
        expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e] && k[e]; }, to(cpu));
    }
    if (!workers_) {   // a later card's engine has the first one's
        if (opt_.stay_near) {   // before any thread that reads the experts is started
            std::vector<std::string> files = gg_->paths();
            if (dg_) files.insert(files.end(), dg_->paths().begin(), dg_->paths().end());
            node_ = stay_near(spans, files, threads, node_share_);
        }
        workers_ = std::make_shared<Workers>(threads);
    }
    route_tmp_.assign((size_t) workers_->threads() * 2 * n_expert_, 0.f);
    start_swaps();
    reset();
    std::vector<std::pair<int, int>> outside;
    if (opt_.lock_experts) {
        locked_.assign(layers_.size() * (size_t) n_expert_, 0);
        for (size_t il = 0; il < layers_.size(); ++il)
            for (int e = 0; layers_[il].moe && e < n_expert_; ++e)
                if (!layers_[il].slot[(size_t) e]) outside.emplace_back((int) il, e);
    }
    // nothing is read from the files when every expert is in VRAM
    if (!all_cached()) {
#if defined(STRATA_GPU_METAL)
        if (opt_.metal_balanced) {
            if (metal_warm_bytes_ > 0) {
                struct Warm {
                    int64_t used;
                    std::pair<const uint8_t*, size_t> gate, up, down;
                };
                std::vector<Warm> cold;
                for (size_t il = 0; il < layers_.size(); ++il) {
                    const Layer& l = layers_[il];
                    if (!l.moe || !owns_experts(il)) continue;
                    for (int e = 0; e < n_expert_; ++e) {
                        if (l.slot[(size_t) e]) continue;
                        const size_t i = il * n_expert_ + size_t(e);
                        const int64_t used = (prior_.empty() ? 0 : prior_[i]) + use_[i];
                        cold.push_back({used, {l.exp_gate + size_t(e) * l.gu_stride, l.gu_bytes},
                                             {l.exp_up + size_t(e) * l.u_stride, l.u_bytes},
                                             {l.exp_down + size_t(e) * l.d_bytes, l.d_bytes}});
                    }
                }
                std::stable_sort(cold.begin(), cold.end(), [](const Warm& a, const Warm& b) { return a.used > b.used; });
                const size_t warm_cap = metal_warm_bytes_;
                mapper_ = std::thread([this, cold = std::move(cold), warm_cap] {
                    constexpr size_t page = 16384, check_every = size_t(16) << 20;
                    size_t touched = check_every, total_warmed = 0;
                    bool warned = false;
                    volatile uint8_t seen = 0;
                    for (const Warm& expert : cold) for (const auto& span : {expert.gate, expert.up, expert.down}) {
                        for (size_t at = 0; at < span.second; at += page) {
                            if (map_quit_.load(std::memory_order_relaxed) || total_warmed >= warm_cap) return;
                            if (touched >= check_every) {
                                const auto available = strata::core::available_host_bytes();
                                if (available && *available <= kMetalHostReserve) return;
                                if (!available && !warned) {
                                    std::fprintf(stderr, "strata-poly: host memory is unavailable while warming uncached experts\n");
                                    warned = true;
                                }
                                touched = 0;
                            }
                            seen = uint8_t(seen + span.first[at]);
                            touched += page;
                            total_warmed += page;
                        }
                        if (span.second) seen = uint8_t(seen + span.first[span.second - 1]);
                    }
                });
            }
        } else
#endif
        if (kept_warm_) {
            // Warm kept_ experts in profile-rank order (hottest outside VRAM first), flipping kept_warm_[x] = 1 only
            // after each expert's pages are genuinely faulted into RAM so cold experts stay on fast pool_ / O_DIRECT.
            const size_t ne = (size_t) n_expert_;
            std::vector<std::pair<int64_t, size_t>> order;
            for (size_t il = 0; il < layers_.size(); ++il) {
                const Layer& L = layers_[il];
                if (!L.moe || !owns_experts(il)) continue;
                for (size_t e = 0; e < ne; ++e) {
                    const size_t x = il * ne + e;
                    if (!L.slot[e] && kept_[x]) order.push_back({prior_.empty() ? 0 : prior_[x], x});
                }
            }
            std::stable_sort(order.begin(), order.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            std::vector<size_t> warm_ids;
            warm_ids.reserve(order.size());
            for (const auto& p : order) warm_ids.push_back(p.second);
            mapper_ = std::thread([this, warm_ids = std::move(warm_ids), outside = std::move(outside)] {
                const size_t ne = (size_t) n_expert_;
                for (const size_t x : warm_ids) {
                    map_wait_idle();
                    if (map_quit_.load(std::memory_order_relaxed)) return;
                    const size_t il = x / ne, e = x % ne;
                    expert_bytes(layers_[il], (int) e, (int) e + 1, touch_pages);
                    kept_warm_[x].store(1, std::memory_order_release);
                }
                if (!outside.empty()) lock_outside(outside);
            });
        } else {
            mapper_ = std::thread([this, cpu = std::move(cpu), outside = std::move(outside)] {
                std::function<void()> wait_idle;
                if (mapper_pause_on_) wait_idle = [this] { map_wait_idle(); };
                map_pages(cpu, *gg_, map_quit_, wait_idle);
                if (!outside.empty()) lock_outside(outside);
            });
        }
    }
}

void Engine::load_drafter() {
    check_draft_block();
    auto part = [&](const char* n, int64_t a, int64_t b, Want w) {
        return upload(tensor(n_layer_, n), blk(n_layer_, n), a, b, w);
    };
    d_proj_ = part("nextn.eh_proj.weight", 2 * n_embd_, n_embd_, kAnyMat);
    d_enorm_ = part("nextn.enorm.weight", n_embd_, 1, kF32);
    d_hnorm_ = part("nextn.hnorm.weight", n_embd_, 1, kF32);
    // without a norm of its own, the block's output goes through the model's
    d_head_ = tensor(n_layer_, "nextn.shared_head_norm.weight")
                  ? part("nextn.shared_head_norm.weight", n_embd_, 1, kF32)
                  : out_norm_;
}

// Per-token buffers hold rows_ tokens, row after row.
void Engine::shared_scratch() {
    const size_t n = (size_t) rows_, e = n * n_embd_;
    const size_t ed = (size_t) moe_dim();
    const int gu_mult = no_gate_ ? 1 : 2;
    const size_t ff = std::max(n, (size_t) card_rows()) * std::max({n_ff_, n_ff_shexp_, gu_mult * n_ff_exp_});
    // the draft block works in it too (draft_input()); read() keeps two calls' rows in it
    r_ = fbuf(std::max(streams(), draft_ ? 3 : 1) * (size_t) (read_rows_ > rows_ ? 2 : 1) * rows_ * n_embd_);
    cur_ = fbuf(e);
    xn_ = fbuf(e);
    ao_ = fbuf(e);
    fo_ = fbuf(e);
    g_ = fbuf(ff);   // a routed expert's gate and up rows come out of one launch, back to back
    u_ = fbuf(ff);
    h_ = fbuf(ff);
    d_ = fbuf((size_t) card_rows() * ed);   // the routed experts of a few tokens, until they are added up
    rl_ = fbuf(n * n_expert_);
    logits_ = fbuf((size_t) n_vocab_);
    // BF16 prompt GEMM scratch: native sm_80+ BF16 Tensor Core GEMM only needs tiny BF16 activation scratch
    // (bf16_x_), saving up to 1.85 GiB over widening BF16 weight matrices into wf_!
    if (rows_ >= kStageRows && std::max(bf16_max_, f32_rows_max_) > 0) {
        if (gemm_bf16_supported()) {
            const size_t x_dense = (size_t) rows_ * (size_t) std::max({n_embd_, n_ff_, n_ff_shexp_, widest()});
            const size_t x_moe =
                f32_rows_any_ ? (size_t) rows_ * (size_t) n_used_ * (size_t) std::max((int) ed, n_ff_exp_) : 0;
            bf16_x_max_ = std::max(x_dense, x_moe);
            bf16_x_ = (uint16_t*) fbuf((bf16_x_max_ + 1) / 2);
        } else {
            wf_ = fbuf(std::max(bf16_max_, f32_rows_max_));
        }
    }
    if (bf16_card_any_) bx_ = fbuf(e);
    if (mmq_) {
        const size_t rr = n * n_used_;
        gu_ = fbuf(rr * (size_t) gu_mult * n_ff_exp_);
        hx_ = fbuf(rr * n_ff_exp_);
        dx_ = fbuf(rr * ed);
        hf_ = fbuf(rr);
    }
}

// The sequence's state, the caches and every buffer, once the weights are known.
void Engine::alloc() {
    // --dump-layers prints one token's stages
    rows_ = opt_.dump ? 1 : std::min(opt_.prompt_batch, opt_.max_context);
    // Scale the pinned residual budget for multi-stream hyper-connection models (e.g. NemoChonk 3-stream) when host
    // RAM has comfortable headroom so a 32K prompt runs in ONE pass over uncached experts instead of 3 separate passes.
    size_t read_budget = kReadBytes;
    if (streams() > 1 && !tight_) {
        const size_t avail = ram_available();
        if (avail >= (8ULL << 30)) read_budget = std::min<size_t>(kReadBytes * (size_t) streams(), 1280ULL << 20);
    }
    const size_t most = std::min<size_t>(read_budget / ((size_t) streams() * n_embd_ * sizeof(float)), opt_.max_context);
    read_rows_ = rows_ < kStageRows ? rows_ : std::max(rows_, (int) most / rows_ * rows_);
    rec_n_ = recurrent_floats();
    state_n_ = rec_n_ + (draft_ ? (size_t) n_embd_ : 0);
    const size_t state_floats = state_n_ + (draft_ ? (size_t) rows_ * n_embd_ : 0);
    state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
    if (draft_) {
        hn_ = state_ + rec_n_;
        h_guess_ = (Likeliest*) hmalloc(sizeof(Likeliest), "pinned memory");   // likeliest() writes it
    }
    if (block_guess_ || external_block_drafter())
        h_block_ = (Likeliest*) hmalloc((size_t) opt_.window * sizeof(Likeliest), "pinned memory");
    // window(): the state after tokens of it, for keep(), and every token's logits
    snap_places_ = snaps_spread() ? std::min(opt_.window - 1, kSnapPlaces) : opt_.window - 1;
    if (snap_places_ > 0)
        snap_ = (float*) dmalloc(size_t(snap_places_) * rec_n_ * sizeof(float), "the recurrent state");
    const size_t logit_rows = (size_t) std::max(opt_.window, opt_.batch + 1);   // window()'s, step()'s
    wlogits_ = (float*) dmalloc(logit_rows * n_vocab_ * sizeof(float), "scratch");
    h_wlogits_ = (float*) hmalloc(logit_rows * n_vocab_ * sizeof(float), "pinned memory");
    alloc_caches();
    cover(1);   // a short conversation's rows, before the expert cache is sized
    // --batch: the other sequences, each with a state and caches of its own (bind())
    seqs_.resize((size_t) opt_.batch + 1);
    for (int s = 1; s <= opt_.batch; ++s) {
        park_bound();
        bound_ = s;
        pos_ = kv_rows_ = kv_reach_ = 0;
        ahead_pos_ = -1;
        state_ = (float*) dmalloc(state_floats * sizeof(float), "the recurrent state");
        ck(cudaMemset(state_, 0, state_n_ * sizeof(float)), "the recurrent state");
        if (draft_) hn_ = state_ + rec_n_;
        alloc_caches();
        cover(1);
    }
    if (bound_ != 0) {
        park_bound();
        take_bound(0);
    }

    // A prompt batch runs a layer's routed experts through MMQ when the card has a tile for each of their types
    // (batched()).  The model's layers: the draft block's experts never run a batch at a time.
    const size_t n = (size_t) rows_;
    bool tiles = false, mixed_tiles = false;
    const int ed = moe_dim();
    size_t one_expert = 0;
    for (int il = 0; il < n_layer_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        // a mixed layer multiplies gate and up apart (moe_rows()), each a matrix of n_ff rows
        const int gu_m = L.no_gate ? n_ff_exp_ : 2 * n_ff_exp_;
        const bool gu_fits = L.mixed() ? Mmq::fits((int) L.gu_type, n_ff_exp_, ed) &&
                                             Mmq::fits((int) L.u_type, n_ff_exp_, ed)
                                       : Mmq::fits((int) L.gu_type, gu_m, ed);
        // NVFP4 experts only where the family applies their scales (nvfp4_experts_)
        const bool nvfp4_ok = nvfp4_experts_ || (L.gu_type != 40 && L.u_type != 40 && L.d_type != 40);
        L.mmq = !L.cpu_only && nvfp4_ok && opt_.gpu_experts && rows_ >= opt_.stage_rows && gu_fits &&
                Mmq::fits((int) L.d_type, ed, n_ff_exp_);
        tiles = tiles || L.mmq;
        // the pointer-table kernels have no tile for rows that are not a multiple of 128 (Mmq::mul_tab), and multiply
        // gate and up as one matrix, so a mixed layer (poly.8: gate and up of different types) goes one launch per
        // run of slots (Pro-Strata, merging poly.8)
        L.tab = L.mmq && opt_.mmq_tab && !L.mixed() && Mmq::tab((int) L.gu_type) && Mmq::tab((int) L.d_type) &&
                gu_m % 128 == 0 && ed % 128 == 0;
        if (L.mmq && opt_.mmq_tab && !L.tab && !tab_warned_) {
            tab_warned_ = true;
            std::fprintf(stderr, "strata-poly: layer %d's cached experts go one launch per run of slots: %s\n", il,
                         L.mixed() ? "its gate and up have different types"
                         : Mmq::tab((int) L.gu_type) && Mmq::tab((int) L.d_type)
                             ? "the expert width is not a multiple of 128"
                             : "this build has no pointer-table MMQ for their types (STRATA_POLY_MMQ_TAB)");
        }
        mixed_tiles = mixed_tiles || (L.mmq && L.mixed());
        one_expert = std::max(one_expert, L.gu_step + L.d_bytes);
        // BF16 experts have no MMQ tile: a prompt batch converts each staged one to floats and multiplies it by
        // cuBLAS (moe_rows()); answers and batches under 64 tokens stay on the CPU (batched())
        static const bool bf16_rows = [] {
            const char* v = std::getenv("STRATA_POLY_BF16_ROWS");
            return !v || std::strcmp(v, "0") != 0;
        }();
        L.f32rows = bf16_rows && L.cpu_only && !L.mixed() && opt_.gpu_experts && rows_ >= kStageRows &&
                    rows_ >= opt_.stage_rows && L.gu_type == kTypeBF16 && L.d_type == kTypeBF16 && L.gu_step > 0;
        if (L.f32rows)
            f32_rows_max_ = std::max({f32_rows_max_, (size_t) 2 * n_ff_exp_ * n_embd_, (size_t) n_embd_ * n_ff_exp_});
        // H1: the same layers may hold cache slots, a token's experts among them computed on the card.  Only where the
        // family takes its BF16 products a warp a row (bf16_warp_): the kernel these use.
        static const int bf16_slots = [] {
            const char* v = std::getenv("STRATA_POLY_BF16_CACHE");
            return v ? std::max(0, std::atoi(v)) : 32;
        }();
        L.bf16_card = bf16_slots > 0 && bf16_warp_ && L.cpu_only && !L.mixed() && opt_.gpu_experts &&
                      L.gu_type == kTypeBF16 && L.d_type == kTypeBF16;
        if (L.bf16_card) {
            bf16_slots_ = bf16_slots;
            bf16_card_any_ = true;
        }
    }
    if (tiles) mmq_ = std::make_unique<Mmq>();
    {   // the batch path's tables and scratch come with mmq_
        int n_f32 = 0;
        for (Layer& L : layers_) {
            if (!mmq_) L.f32rows = false;
            n_f32 += L.f32rows;
        }
        f32_rows_any_ = n_f32 > 0;
        if (!f32_rows_any_) f32_rows_max_ = 0;
        if (f32_rows_any_)
            std::fprintf(stderr, "strata-poly: %d layers' BF16 experts take prompt batches on the card "
                                 "(STRATA_POLY_BF16_ROWS=0 keeps them on the CPU)\n", n_f32);
        int n_bf = 0;
        for (const Layer& L : layers_) n_bf += L.bf16_card;
        if (n_bf > 0)
            std::fprintf(stderr, "strata-poly: %d layers' BF16 experts may take cache slots (%d a layer to start) and "
                                 "answer on the card there (STRATA_POLY_BF16_CACHE=N, 0 keeps them on the CPU)\n",
                         n_bf, bf16_slots_);
    }

    shared_scratch();   // the first pass only counts
    assign_scratch();
    scratch_ = (float*) dmalloc(scratch_at_ * sizeof(float), "scratch");
    scratch_at_ = 0;
    shared_scratch();
    assign_scratch();

    const int q_max = std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, widest(), 256});
    const int q_max_256 = (q_max + 255) / 256 * 256;
    xq_ = dmalloc(n * kernels::native_q8_1_bytes(n_embd_), "scratch");
    q8_ = dmalloc(std::max(n, (size_t) card_rows()) * kernels::native_q8_1_bytes(q_max_256), "scratch");
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
    q8_il_ = dmalloc(kernels::native_q8_1_il_bytes(q_max_256, 4), "scratch");
#endif

    h_r_ = (float*) hmalloc(n * streams() * n_embd_ * sizeof(float), "pinned memory");
    const size_t at_rows = (size_t) std::max(opt_.window, opt_.batch + 1);   // window()'s tokens, step()'s
    at_ = (long long*) dmalloc(at_rows * 2 * sizeof(long long), "scratch");
    h_at_ = (long long*) hmalloc(at_rows * 2 * sizeof(long long), "pinned memory");
    h_rl_ = (float*) hmalloc(n * n_expert_ * sizeof(float), "pinned memory");
    h_x_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    h_cpu_ = (float*) hmalloc(n * n_embd_ * sizeof(float), "pinned memory");
    h_logits_ = (float*) hmalloc((size_t) n_vocab_ * sizeof(float), "pinned memory");

    if (mmq_) {
        const size_t rr = n * n_used_,
                     tab = (4 * rr + 3 * (size_t) n_expert_ + 3 + n + 4 + kClasses * ((size_t) n_expert_ + 1) +
                            2 * kMaxStagedTiles * (2 * (size_t) n_expert_ + 2)) * sizeof(int32_t);
        mq_ = dmalloc(Mmq::q8_bytes((int64_t) rr, ed), "scratch");
        mq2_ = dmalloc(Mmq::q8_bytes((int64_t) rr, n_ff_exp_), "scratch");
        if (mixed_tiles) mqu_ = dmalloc(Mmq::q8_bytes((int64_t) rr, ed), "scratch");
        mqx_ = dmalloc(Mmq::q8_bytes(rows_, q_max), "scratch");
        d_ids_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        d_grp_ = (int32_t*) dmalloc(((size_t) 4 * (size_t) card_rows() + 2) * sizeof(int32_t), "scratch");
        d_wts_ = (float*) dmalloc(rr * sizeof(float), "scratch");
        h_ids_ = (int32_t*) hmalloc(rr * sizeof(int32_t), "pinned memory");
        if (f32_rows_any_) {
            h_inv_ = (int32_t*) hmalloc(rr * sizeof(int32_t), "pinned memory");
            d_inv_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        }
        d_slots_ = (void**) dmalloc(layers_.size() * (size_t) n_expert_ * sizeof(void*), "scratch");
        tab_ = (int32_t*) dmalloc(tab, "scratch");
        h_tab_ = (int32_t*) hmalloc(tab, "pinned memory");
        iota_ = (int32_t*) dmalloc(rr * sizeof(int32_t), "scratch");
        std::vector<int32_t> ramp(rr);
        std::iota(ramp.begin(), ramp.end(), 0);
        ck(cudaMemcpy(iota_, ramp.data(), rr * sizeof(int32_t), cudaMemcpyHostToDevice), "scratch");

        // One layer's experts pass through it at a time, so it never holds more than a layer has.  A model of
        // small experts has a few hundred MiB a layer, and the rest of the default would be VRAM that the
        // expert cache of a small card does without.
        //
        // By default, where a read can widen it (VMM, one card), it is 128 MiB and a read of several batches
        // widens it to a layer: it is the expert cache's VRAM while an answer is written.  On the laptop Gemma 4
        // cached 1,166 experts in place of 1,013 and Qwen3.6 2,712 in place of 2,444; prompts of 3,000 to 6,000
        // tokens read up to 2% slower.  A batch alone (up to --prompt-batch tokens) reads with the narrow one: 300
        // and 1,000 tokens no slower.  Without the widening, 128 MiB read 6,000 tokens 20% slower.  ROCm keeps the old
        // default: it gives back VRAM only with its addresses (vmm_unmap()), and a read's widening is untested there.
        // A GPU that shares the system's memory takes 128 MiB without the widening: the Steam Deck's own setting since
        // 7 November 2026 (--stage-mib 128), where 2,048 would be GTT the expert cache does without.
        const bool widens = vmm_ && !split_;
#ifdef STRATA_VMM_RELEASE_WITH_ADDRESSES
        const bool lend = false;
#else
        const bool lend = widens;
#endif
        const int def_stage_mib = (lend && no_gate_ && !shares_memory() && !tight_) ? 256 : (lend || shares_memory() ? 128 : 2048);
        const int stage_mib = opt_.stage_mib > 0 ? opt_.stage_mib : def_stage_mib;
        // Single-up high-expert-count models (NemoChonk MXFP4: 512 small experts/layer): 1024 MiB wide staging
        // gives 2x512 MiB ping-pong halves (only 3 rounds/layer and ~38% Round-0 overlap behind Stage 1), then
        // immediately shrinks back to 128 MiB after prefill so decode keeps the full VRAM expert cache!
        const int def_read_mib = no_gate_ ? 1408 : 2048;
        const int read_mib = opt_.stage_read_mib >= 0 ? opt_.stage_read_mib : opt_.stage_mib > 0 || !lend ? 0 : def_read_mib;
        stage_bytes_ = std::max(std::min((size_t) stage_mib << 20, (size_t) n_expert_ * one_expert), one_expert);
        const size_t want_chunk = (no_gate_ && !shares_memory() && ram_available() >= (size_t(16) << 30))
                                      ? (size_t(128) << 20)
                                      : kChunkBytes;
        chunk_bytes_ = std::max(want_chunk, one_expert);
        // With stage_read_mib the buffer's addresses are reserved for the larger size, and a read maps the rest.
        stage_narrow_ = stage_wide_ = stage_bytes_;
        if (widens && read_mib > 0)
            stage_wide_ = std::max(stage_bytes_, std::min((size_t) read_mib << 20, (size_t) n_expert_ * one_expert));
#if defined(STRATA_GPU_METAL)
        if (!opt_.metal_balanced)
#endif
            ensure_stage();
        for (void** e : {&ev_stage_[0], &ev_stage_[1], &ev_pp_up_[0], &ev_pp_up_[1], &ev_pp_st_[0], &ev_pp_st_[1],
                         &ev_ahead_, &ev_free_}) {
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t up = nullptr;
        ck(cudaStreamCreateWithFlags(&up, cudaStreamNonBlocking), "cudaStreamCreate");
        up_ = up;
        ids_.resize(rr);
        first_.resize((size_t) n_expert_);

        for (void** e : {&ev_in_[0], &ev_in_[1], &ev_out_[0], &ev_out_[1]}) {   // read()
            cudaEvent_t ev = nullptr;
            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
            *e = ev;
        }
        cudaStream_t rs = nullptr;
        ck(cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking), "cudaStreamCreate");
        rs_ = rs;
    }
    use_.assign(layers_.size() * n_expert_, 0);
}

void Engine::save_profile() const {
    if (opt_.profile.empty() || prior_binary_) return;
    const std::string tmp = opt_.profile + ".tmp";
    // every card's engine counts its own layers' experts, and the last one's profile has the draft block's too
    const Engine* last = this;
    while (last->next_) last = last->next_.get();
    std::vector<int64_t> all = last->prior_;
    for (const Engine* e = this; e; e = e->next_.get()) {
        if (all.size() < e->use_.size()) all.resize(e->use_.size(), 0);
        for (size_t i = 0; i < e->use_.size(); ++i) all[i] += e->use_[i];
    }
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    for (size_t i = 0; i < all.size(); ++i) {
        const int64_t n = all[i];
        if (n > 0)
            std::fprintf(f, "%d %d %lld\n", (int) (i / (size_t) n_expert_), (int) (i % (size_t) n_expert_),
                         (long long) n);
    }
    const bool written = std::fclose(f) == 0;
    std::error_code ec;
    if (written) std::filesystem::rename(tmp, opt_.profile, ec);   // std::rename replaces no file on Windows
    if (!written || ec) throw std::runtime_error("cannot write " + opt_.profile);
}

void Engine::reset() {
    OnCard here(device_, split_);
    ck(cudaMemsetAsync(state_, 0, state_n_ * sizeof(float), cs(st_)), "reset");
    pos_ = 0;
    ahead_pos_ = -1;
    if (next_) next_->reset();
}

// STRATA_FREEZE_EXPERTS: the freeze is for the engine's whole run, not one request — a greedy answer
// has to be a function of the request alone, and with a cache that changes between requests it is
// not.  The followers' uploads pile up in their slots (kSent) and are claimed by the one call below,
// which the operator's VRAM resize makes between requests; after it, unfreeze stays off and the
// cache is as the resize left it for every request after.
void Engine::unfreeze_experts() {
    freeze_experts_ = false;
    if (next_) next_->unfreeze_experts();
}

void Engine::refreeze_experts() {
    if (!freeze_experts_asked_) return;
    freeze_experts_ = true;
    if (next_) next_->refreeze_experts();
}

void Engine::save_state(uint8_t* dst) {
    OnCard here(device_, split_);
    ck(cudaStreamSynchronize(cs(st_)), "save state");
    for (int il = 0; il < (int) layers_.size(); ++il)
        if (runs(il)) save_layer(il, pos_, dst);
    save_last(pos_, dst);
    if (next_) next_->save_state(dst + card_state_bytes());
}

// What the state has that is no layer's: the model's output for the last token, which the draft block pairs the
// next one with.  It lies behind the layers' state.
void Engine::save_last(int64_t, uint8_t* dst) {
    if (!draft_) return;
    ck(cudaMemcpy(dst + rec_n_ * sizeof(float), hn_, (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToHost),
       "save state");
}

void Engine::load_state(const uint8_t* src, int64_t pos) {
    if (pos < 0 || pos > opt_.max_context) throw std::logic_error("load_state: the position is outside the context");
    OnCard here(device_, split_);
    ck(cudaStreamSynchronize(cs(st_)), "load state");
    ck(cudaMemcpy(state_, src, state_n_ * sizeof(float), cudaMemcpyHostToDevice), "load state");
    load_extra(src + state_n_ * sizeof(float), pos);
    pos_ = pos;
    ahead_pos_ = -1;
    if (next_) next_->load_state(src + card_state_bytes(), pos);
}

void Engine::save_rows(int64_t first, int64_t n, uint8_t* dst) {
    OnCard here(device_, split_);
    save_card_rows(first, n, dst);
    if (next_) next_->save_rows(first, n, dst + (size_t) n * card_row_bytes());
}

void Engine::load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    OnCard here(device_, split_);
    load_card_rows(src, from, count, first, n);
    if (next_) next_->load_rows(src + (size_t) count * card_row_bytes(), from, count, first, n);
}

// The CPU reads an expert the card has only after an answer moves it out of the cache (follow() gives away the
// slot of the least used one), and a page brought back while an answer is written costs that answer: with every
// cached expert's pages dropped at load, LFM2.5's first short chat moved 624 of its 838 cached experts out and
// wrote at 70 tokens/s in place of 80.  So of the card's experts only the half used most lately go, the last to
// move out (the same chat at 90 tokens/s, as with nothing dropped).  The CPU's experts past the RAM budget go too,
// and the pinned rows of a long read: 256 MiB after Qwen3.6's 32K prompt, held for the next one that long.
// It runs once after the load as well.  Before an answer only the profile's counts order the card's experts, and
// that half still held LFM2.5's first short chat to 61 tokens/s in place of 67, so it goes then only under the RAM
// budget: Qwen3.6 held 5.3 GiB after the load with --ram-experts-mib 3072 in place of 7.1.  Under the budget all of
// the card's experts go: one the cache moves out comes to the CPU through pool_, read from the files.
// Options::lock_experts, on mapper_ once map_pages() is done: the experts outside VRAM at the load, locked one by
// one so that relock() knows which are.  Windows locks no more pages than the working-set minimum leaves room
// for, so it is raised once, by those experts and 512 MiB for the rest of the process.  It says what it got.
void Engine::lock_outside(const std::vector<std::pair<int, int>>& outside) {
    size_t want = 0, got = 0;
    for (const auto& [il, e] : outside)
        expert_bytes(layers_[(size_t) il], e, e + 1, [&](const uint8_t*, size_t n) { want += n; });
#ifdef _WIN32
    const HANDLE self = GetCurrentProcess();
    SIZE_T lo = 0, hi = 0;
    DWORD flags = 0;
    if (GetProcessWorkingSetSizeEx(self, &lo, &hi, &flags)) {
        const SIZE_T min = lo + want + ((SIZE_T) 512 << 20);
        SetProcessWorkingSetSizeEx(self, min, std::max(hi, min + ((SIZE_T) 512 << 20)),
                                   QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
    }
#endif
    bool refused = false;
    for (const auto& [il, e] : outside) {
        if (map_quit_.load(std::memory_order_relaxed)) return;
        bool ok = true;
        size_t n = 0;
        expert_bytes(layers_[(size_t) il], e, e + 1, [&](const uint8_t* p, size_t b) {
            ok = ok && lock_pages(p, b, true);
            n += b;
        });
        if (!ok) {
            refused = true;
            break;
        }
        locked_[(size_t) il * n_expert_ + e] = 1;
        got += n;
    }
    const double gib = 1.0 / (1ull << 30);
    if (!refused) {
        std::fprintf(stderr, "strata-poly: %.1f GiB of experts outside VRAM locked in RAM (--lock-experts)\n",
                     want * gib);
    } else {
#ifdef _WIN32
        char why[64];
        std::snprintf(why, sizeof why, "VirtualLock refused the rest (error %lu)", GetLastError());
#else
        char why[96];
        rlimit r{};
        if (getrlimit(RLIMIT_MEMLOCK, &r) == 0 && r.rlim_cur != RLIM_INFINITY)
            std::snprintf(why, sizeof why, "mlock refused the rest: ulimit -l is %llu MiB",
                          (unsigned long long) (r.rlim_cur >> 20));
        else
            std::snprintf(why, sizeof why, "mlock refused the rest");
#endif
        std::fprintf(stderr, "strata-poly: --lock-experts locked %.1f of the %.1f GiB of experts outside VRAM; %s, "
                             "so they stay in the file cache\n", got * gib, want * gib, why);
    }
    locks_ready_.store(true, std::memory_order_release);
}

// Options::lock_experts, between requests: the experts the cache took since are unlocked, then the ones it gave
// up are locked, until the system refuses one.  The split changes while an answer is written (follow()) and when
// the cache is cut or sized again; this keeps the locked ones the CPU's without a lock at each of those.  Nothing
// before lock_outside() is done.
void Engine::relock() {
    if (!opt_.lock_experts || !locks_ready_.load(std::memory_order_acquire)) return;
    for (int pass = 0; pass < 2; ++pass)
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            if (!L.moe || !owns_experts(il)) continue;
            for (int e = 0; e < n_expert_; ++e) {
                uint8_t& k = locked_[il * (size_t) n_expert_ + e];
                const bool outside = !L.slot[(size_t) e];
                if (pass == 0 && k && !outside) {
                    expert_bytes(L, e, e + 1, [](const uint8_t* p, size_t n) { lock_pages(p, n, false); });
                    k = 0;
                } else if (pass == 1 && !k && outside) {
                    bool ok = true;
                    expert_bytes(L, e, e + 1, [&](const uint8_t* p, size_t n) { ok = ok && lock_pages(p, n, true); });
                    if (!ok) return;
                    k = 1;
                }
            }
        }
}

void Engine::trim() {
    relock();   // first: under Linux the pages dropped below must not be locked
    struct Held {
        float recent;
        int64_t used;
        int il, e;
    };
    std::vector<Held> held;
    const bool answered = std::any_of(use_.begin(), use_.end(), [](int64_t u) { return u > 0; });
    for (int il = 0; il < (int) layers_.size() && (answered || opt_.ram_experts_mib >= 0); ++il)
        if (layers_[(size_t) il].moe)
            for (int e = 0; e < n_expert_; ++e)
                if (layers_[(size_t) il].slot[(size_t) e]) {
                    const size_t i = (size_t) il * n_expert_ + e;
                    held.push_back({recent_.empty() ? 0.f : recent_[i], (prior_.empty() ? 0 : prior_[i]) + use_[i],
                                    il, e});
                }
    const size_t n = pool_ ? held.size() : held.size() / 2;
    std::partial_sort(held.begin(), held.begin() + (ptrdiff_t) n, held.end(), [](const Held& a, const Held& b) {
        return a.recent != b.recent ? a.recent > b.recent : a.used > b.used;
    });
    for (size_t i = 0; i < n; ++i) expert_bytes(layers_[(size_t) held[i].il], held[i].e, held[i].e + 1, drop_pages);
    if (pool_)   // and the CPU's outside kept_, which come from pool_; kept_'s stay for the next answer
        for (size_t il = 0; il < layers_.size(); ++il) {
            const Layer& L = layers_[il];
            const uint8_t* k = kept_.data() + il * (size_t) n_expert_;
            if (L.moe && owns_experts(il))
                expert_runs(L, n_expert_, [&](int e) { return !L.slot[(size_t) e] && !k[e]; }, drop_pages);
        }
    hfree(h_res_);
    h_res_ = nullptr;
    h_res_rows_ = 0;
    free_primo_scratch();
    if (pool_ && !answered) pool_fill();
    if (pool_) {
        std::fill(prompt_use_.begin(), prompt_use_.end(), 0.f);
        prompt_rows_ = 0;
    }
    if (next_) next_->trim();
    else drop_images();   // once, by the last card's engine
}

void Engine::free_primo_scratch() {
    if (!h_pm_xn_ && !h_pm_fo_ && !h_pm_carry_ && !h_pm_tab_[0] && !h_pm_tab_[1] && !h_pm_ids_ && !h_pm_w_) return;
    hfree(h_pm_xn_);
    hfree(h_pm_fo_);
    hfree(h_pm_carry_);
    hfree(h_pm_tab_[0]);
    hfree(h_pm_tab_[1]);
    hfree(h_pm_ids_);
    hfree(h_pm_w_);
    h_pm_xn_ = h_pm_fo_ = h_pm_carry_ = nullptr;
    h_pm_tab_[0] = h_pm_tab_[1] = nullptr;
    h_pm_ids_ = nullptr;
    h_pm_w_ = nullptr;
    h_pm_rows_ = h_pm_carry_w_ = 0;
    h_pm_tab_bytes_ = 0;
    h_pm_id_cap_ = 0;
}

// n bytes of the mapped files from src into dst, read through the file cache instead of the mapping, so that the
// pages stay out of this process's working set; false when src is in none of the files or the read fails.  A
// thread keeps a handle to each file.  For the experts the RAM budget leaves out (Options::ram_experts_mib), which
// a prompt batch copies to the card: through the mapping they came back into the working set a fault at a time.
bool Engine::read_file(uint8_t* dst, const uint8_t* src, size_t n) const {
    const FileView* v = nullptr;
    for (const FileView& f : views_)
        if (src >= f.base && src + n <= f.base + f.bytes) v = &f;
    if (!v) return false;
    const uint64_t off = (uint64_t) (src - v->base);
#ifdef _WIN32
    struct Handles {
        std::map<std::string, HANDLE> h;
        ~Handles() {
            for (auto& [path, fh] : h) CloseHandle(fh);
        }
    };
    thread_local Handles mine;
    HANDLE& fh = mine.h[v->path];
    if (!fh) fh = CreateFileA(v->path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return false;
    for (size_t done = 0; done < n;) {
        OVERLAPPED o{};
        o.Offset = (DWORD) (off + done);
        o.OffsetHigh = (DWORD) ((off + done) >> 32);
        DWORD got = 0;
        const DWORD want = (DWORD) std::min<size_t>(n - done, size_t(1) << 30);
        if (!ReadFile(fh, dst + done, want, &got, &o) || got == 0) return false;
        done += got;
    }
#else
    struct Fds {
        std::map<std::string, int> fd;
        ~Fds() {
            for (auto& [path, f] : fd)
                if (f >= 0) ::close(f);
        }
    };
    thread_local Fds mine;
    auto it = mine.fd.find(v->path);
    if (it == mine.fd.end()) {
        const int fd = ::open(v->path.c_str(), O_RDONLY | O_CLOEXEC);
#ifdef __linux__
        if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
        it = mine.fd.emplace(v->path, fd).first;
    }
    if (it->second < 0) return false;
    for (size_t done = 0; done < n;) {
        const ssize_t got = ::pread(it->second, dst + done, n - done, (off_t) (off + done));
        if (got <= 0) return false;
        done += (size_t) got;
    }
#endif
    return true;
}

const Stats& Engine::stats() const {
    if (!next_) return stats_;
    all_stats_ = stats_;   // the tokens are counted once
    for (const Engine* e = next_.get(); e; e = e->next_.get()) {
        const Stats& s = e->stats_;
        all_stats_.gpu_experts += s.gpu_experts;
        all_stats_.cpu_experts += s.cpu_experts;
        all_stats_.staged_experts += s.staged_experts;
        all_stats_.batch_cached += s.batch_cached;
        all_stats_.batch_staged += s.batch_staged;
        all_stats_.swapped_experts += s.swapped_experts;
        all_stats_.tail_experts += s.tail_experts;
        all_stats_.cpu_ms += s.cpu_ms;
        all_stats_.route_wait_ms += s.route_wait_ms;
    }
    return all_stats_;
}

void Engine::embed(int32_t token, float* dst) const {
    const uint8_t* row = tok_embd_ + (size_t) token * tok_row_;
    if (tok_type_ == kTypeF32) std::memcpy(dst, row, (size_t) n_embd_ * sizeof(float));
    else ggml_get_type_traits((ggml_type) tok_type_)->to_float(row, dst, n_embd_);
}

void Engine::images(const Image* im, int n) {
    for (int i = 0; i < n; ++i) {
        const Image& a = im[i];
        if (a.n < 1 || a.nx < 1 || a.n % a.nx != 0 || !a.rows || a.at < (i ? im[i - 1].at + im[i - 1].n : 0))
            throw std::logic_error("images: a picture's rows are not a grid, or the pictures are out of order");
    }
    images_.assign(im, im + n);
    ++images_set_;
    if (next_) next_->images(im, n);   // positions and masks depend on where the pictures are
}

const Image* Engine::image_at(int64_t row) const {
    for (const Image& im : images_)
        if (row >= im.at && row < im.at + im.n) return &im;
    return nullptr;
}

// What the model reads at a row of the sequence: a picture's row there, else the token's embedding.  True for a
// picture's row, which goes in as the encoder made it (llama.cpp scales token embeddings only).
bool Engine::input(int32_t token, int64_t row, float* dst) const {
    if (const Image* im = image_at(row)) {
        std::memcpy(dst, im->rows + (size_t) (row - im->at) * n_embd_, (size_t) n_embd_ * sizeof(float));
        return true;
    }
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    embed(token, dst);
    return false;
}

void Engine::dbg(const char* name, int il, const float* dev, int n) {
    if (!opt_.dump) return;
    std::vector<float> h((size_t) n);
    ck(cudaStreamSynchronize(cs(st_)), "dump");
    ck(cudaMemcpy(h.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost), "dump");
    double sum = 0, abs = 0;
    for (float v : h) {
        sum += v;
        abs += std::fabs(v);
    }
    std::fprintf(stderr, "dump pos=%lld blk=%d %-8s n=%d sum=%.6f abs=%.6f first=%.6f %.6f %.6f\n", (long long) pos_,
                 il, name, n, sum, abs, h[0], h[1], h[2]);
}

// y = w x for n tokens.  xq is x already in Q8_1, when the caller has it.  rows_per_x below n_out gives each group
// of rows its own input (see gemv_f32); only the float types take it.
int Engine::bf16_min_n() const noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
    return recording_ ? kStageRows : 8;
#else
    return kStageRows;
#endif
}

int Engine::mmq_min_n() const noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
    return recording_ ? kStageRows : 9;
#else
    return kStageRows;
#endif
}

void Engine::lin(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x) {
    if (w.type == kTypeF32 || w.type == kTypeBF16) {
        const int per = rows_per_x ? rows_per_x : w.n_out;
        const size_t count = (size_t) w.n_in * w.n_out;
        // Native BF16 Tensor Core GEMM on sm_80+: quantize activations to BF16 (tiny) and multiply weights in place.
        // Outside CUDA graph capture, cuBLAS BF16 Tensor Core GEMM already beats multi-col GEMV from n >= 8 (notably
        // Inkling 2 DSpark verify blocks & large vocab projections).
        if (n >= bf16_min_n() && w.type == kTypeBF16 && bf16_x_) {
            const size_t x_elems = (size_t) n * (size_t) (w.n_out / per) * (size_t) w.n_in;
            if (x_elems <= bf16_x_max_) {
                f32_to_bf16(x, bf16_x_, x_elems, st_);
                return gemm_bf16(blas_, (const uint16_t*) w.p, bf16_x_, y, w.n_in, w.n_out, per, n);
            }
        }
        // A prompt batch: one matrix product.  The kernel below has a block for every output of every token,
        // and GLM 5.3 Flash's per-head projections are 32,768 outputs a token.
        if (n >= kStageRows && (w.type == kTypeF32 || (wf_ && count <= bf16_max_))) {
            const float* wf = fp(w);
            if (w.type == kTypeBF16) {
                bf16_to_f32((const uint16_t*) w.p, wf_, count, st_);
                wf = wf_;
            }
            return gemm_f32(blas_, wf, x, y, w.n_in, w.n_out, per, n);
        }
        if (w.type == kTypeF32) return gemv_f32(fp(w), x, y, w.n_in, w.n_out, per, n, st_);
        if (bf16_warp_) return gemv_bf16_warp((const uint16_t*) w.p, x, y, w.n_in, w.n_out, per, n, st_);
        return gemv_bf16((const uint16_t*) w.p, x, y, w.n_in, w.n_out, per, n, st_);
    }
    // a prompt batch (or CUDA speculative verify n >= 9 outside graph capture, avoiding 2x native_mmvq weight reads):
    // llama.cpp's matrix-matrix kernels read the weights once for all the tokens
    if (!xq && mmq_ && n >= mmq_min_n() && Mmq::fits((int) w.type, w.n_out, w.n_in)) {
        // A row too large for the halves its blocks keep their sums in goes in divided by a power of two, and x is
        // left as it was for whatever reads it next (both exact): its product comes out divided by the same.
        const bool guard = half_sum_guard_ && Mmq::half_sums((int) w.type);
        float* xs = const_cast<float*>(x);
        if (guard) guard_half_sums(xs, w.n_in, w.n_in, n, hf_, st_);
        Mmq::quantize(x, nullptr, mqx_, (int) w.type, w.n_in, w.n_in, n, st_);
        if (guard) scale_rows(xs, w.n_in, w.n_in, n, nullptr, hf_, false, st_);
        mmq_->mul(w.p, (int) w.type, w.n_out, w.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, y, w.n_out, st_);
        if (guard) scale_rows(y, w.n_out, w.n_out, n, nullptr, hf_, false, st_);
        return;
    }
    if (!xq) {
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
        if (q8_il_ && n >= 2 && n <= 4 && (w.n_in % 256) == 0 &&
            kernels::native_mmvq_il_supported((int) w.type, n, w.n_out)) {
            kernels::native_quantize_q8_1_il(x, q8_, q8_il_, w.n_in, n, st_);
            kernels::native_mmvq_il((int) w.type, w.p, q8_, q8_il_, y, w.n_in, w.n_out, n, st_);
            return;
        }
#endif
        // the tokens' blocks are back to back, so they quantize as one long vector
        kernels::native_quantize_q8_1(x, q8_, w.n_in * n, 1, st_);
        xq = q8_;
    }
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
    if (n == 1 && (w.n_in % 256) == 0 && kernels::native_mmvq_il_supported((int) w.type, 1, w.n_out)) {
        kernels::native_mmvq_il((int) w.type, w.p, xq, xq, y, w.n_in, w.n_out, 1, st_);
        return;
    }
    if (q8_il_ && n >= 2 && n <= 4 && w.n_out >= 4096 && (w.n_in % 256) == 0 &&
        kernels::native_mmvq_il_supported((int) w.type, n, w.n_out)) {
        kernels::native_q8_1_interleave(xq, q8_il_, w.n_in, n, st_);
        kernels::native_mmvq_il((int) w.type, w.p, xq, q8_il_, y, w.n_in, w.n_out, n, st_);
        return;
    }
#endif
    // a launch takes up to 8 tokens, and each comes out as it would alone
    const size_t token = kernels::native_q8_1_bytes(w.n_in);
    for (int at = 0; at < n; at += 8)
        kernels::native_mmvq((int) w.type, w.p, (const uint8_t*) xq + (size_t) at * token,
                             y + (size_t) at * w.n_out, w.n_in, w.n_out, std::min(8, n - at), st_);
}

void Engine::lin_pair(const Dev& w1, const Dev& w2, const float* x, float* y1, float* y2, int n, const void* xq) {
    if (n < kStageRows && w1.n_in == w2.n_in) {
        if (w1.type == kTypeF32 && w2.type == kTypeF32) {
            gemv_f32_pair(fp(w1), fp(w2), x, y1, y2, w1.n_in, w1.n_out, w2.n_out, n, st_);
            return;
        }
        if (w1.type == kTypeBF16 && w2.type == kTypeBF16 && bf16_warp_ && n <= 8) {
            Bf16Multi m{};
            m.w[0] = (const uint16_t*) w1.p;
            m.x[0] = x;
            m.y[0] = y1;
            m.n_out[0] = w1.n_out;
            m.w[1] = (const uint16_t*) w2.p;
            m.x[1] = x;
            m.y[1] = y2;
            m.n_out[1] = w2.n_out;
            m.count = 2;
            if (gemv_bf16_multi(m, w1.n_in, n, st_)) return;
        }
        const int t1 = (int) w1.type;
        if (w1.type == w2.type && (t1 == 2 || t1 == 6 || t1 == 8 || t1 == 20 || t1 == 14)) {
            const bool skip_b6 = (t1 == 14 && n >= 2 && kernels::native_mmvq_b6_rows() > 0)
#if !defined(__HIPCC__)
                                 || (t1 == 2 && n >= 2)
#endif
                ;
            const bool skip_il = t1 == 14 && n >= 2 && n <= 4 &&
                                 (kernels::native_mmvq_il_supported(14, n, w1.n_out) ||
                                  kernels::native_mmvq_il_supported(14, n, w2.n_out));
            if (!skip_il && !skip_b6) {
                if (!xq) {
                    kernels::native_quantize_q8_1(x, q8_, w1.n_in * n, 1, st_);
                    xq = q8_;
                }
                if (n >= 2 && n <= 8 &&
                    kernels::native_mmvq_pair(t1, w1.p, w2.p, xq, y1, y2, w1.n_in, w1.n_out, n, st_, w2.n_out))
                    return;
                if (n == 1) {
                    kernels::NativeMmvqMany m{};
                    m.w[0] = w1.p; m.x_q8_1[0] = xq; m.y[0] = y1; m.n_out[0] = w1.n_out;
                    m.w[1] = w2.p; m.x_q8_1[1] = xq; m.y[1] = y2; m.n_out[1] = w2.n_out;
                    m.count = 2;
                    if (kernels::native_mmvq_many_fits(t1, m, w1.n_in)) {
                        kernels::native_mmvq_many(t1, m, w1.n_in, st_);
                        return;
                    }
                    const int ts[2] = {t1, t1};
                    if (kernels::native_mmvq_mixed(ts, m, w1.n_in, st_)) return;
                }
            }
        }
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
        if (n == 1 && w1.type != kTypeF32 && w1.type != kTypeBF16 && w2.type != kTypeF32 && w2.type != kTypeBF16) {
            if (!xq) {
                kernels::native_quantize_q8_1(x, q8_, w1.n_in, 1, st_);
                xq = q8_;
            }
            const int types[2] = {(int) w1.type, (int) w2.type};
            kernels::NativeMmvqMany m{};
            m.w[0] = w1.p; m.x_q8_1[0] = xq; m.y[0] = y1; m.n_out[0] = w1.n_out;
            m.w[1] = w2.p; m.x_q8_1[1] = xq; m.y[1] = y2; m.n_out[1] = w2.n_out;
            m.count = 2;
            if (kernels::native_mmvq_mixed(types, m, w1.n_in, st_)) return;
        }
#endif
    }
    if ((n >= kStageRows ||
         (n >= bf16_min_n() && w1.type == kTypeBF16 && w2.type == kTypeBF16) ||
         (!xq && mmq_ && n >= mmq_min_n() && Mmq::fits((int) w1.type, w1.n_out, w1.n_in) &&
          Mmq::fits((int) w2.type, w2.n_out, w2.n_in))) &&
        w1.n_in == w2.n_in) {
        const Dev* ws[2] = {&w1, &w2};
        float* ys[2] = {y1, y2};
        lin_group(ws, ys, 2, x, n);
        return;
    }
    // Share a single Q8_1 quantization (and interleaved layout for n=2..4) across both quantized matrices.
    if (n < kStageRows && w1.n_in == w2.n_in && w1.type != kTypeF32 && w1.type != kTypeBF16 &&
        w2.type != kTypeF32 && w2.type != kTypeBF16) {
        if (!xq) {
            kernels::native_quantize_q8_1(x, q8_, w1.n_in * n, 1, st_);
            xq = q8_;
        }
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
        if (q8_il_ && n >= 2 && n <= 4 && (w1.n_in % 256) == 0 &&
            w1.n_out >= 4096 && w2.n_out >= 4096 &&
            kernels::native_mmvq_il_supported((int) w1.type, n, w1.n_out) &&
            kernels::native_mmvq_il_supported((int) w2.type, n, w2.n_out)) {
            kernels::native_q8_1_interleave(xq, q8_il_, w1.n_in, n, st_);
            kernels::native_mmvq_il((int) w1.type, w1.p, xq, q8_il_, y1, w1.n_in, w1.n_out, n, st_);
            kernels::native_mmvq_il((int) w2.type, w2.p, xq, q8_il_, y2, w2.n_in, w2.n_out, n, st_);
            return;
        }
#endif
    }
    lin(w1, x, y1, n, xq);
    lin(w2, x, y2, n, xq);
}

void Engine::lin_group(const Dev* const* ws, float* const* ys, int count, const float* x, int n) {
    if (count <= 0) return;
    if (count == 1) {
        lin(*ws[0], x, ys[0], n);
        return;
    }
    const bool use_bf16_group = n >= bf16_min_n();
    const bool use_mmq_group = mmq_ && n >= mmq_min_n();
    if (!use_bf16_group && !use_mmq_group) {
        const int n_in = ws[0]->n_in;
        bool done_sm[16] = {};
        // Fuse 2..kBf16MultiMax BF16 projections sharing x into one gemv_bf16_multi launch (decode n <= 8)!
        if (bf16_warp_ && n >= 1 && n <= 8 && (n_in % 8) == 0) {
            Bf16Multi bm{};
            int idxs[kBf16MultiMax];
            for (int i = 0; i < count && i < 16; ++i) {
                const Dev& w = *ws[i];
                if (w.type == kTypeBF16 && w.n_in == n_in && bm.count < kBf16MultiMax) {
                    bm.w[bm.count] = (const uint16_t*) w.p;
                    bm.x[bm.count] = x;
                    bm.y[bm.count] = ys[i];
                    bm.n_out[bm.count] = w.n_out;
                    idxs[bm.count] = i;
                    ++bm.count;
                }
            }
            if (bm.count >= 2 && gemv_bf16_multi(bm, n_in, n, st_)) {
                for (int k = 0; k < bm.count; ++k) done_sm[idxs[k]] = true;
            }
        }
        // Share a single Q8_1 quantization (and interleaved layout for n=2..4) across all quantized projections.
        const void* shared_q8 = nullptr;
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
        bool shared_il = false;
#endif
        for (int i = 0; i < count; ++i) {
            if (i < 16 && done_sm[i]) continue;
            const Dev& w = *ws[i];
            if (w.type != kTypeF32 && w.type != kTypeBF16 && w.n_in == n_in) {
                if (!shared_q8) {
                    kernels::native_quantize_q8_1(x, q8_, n_in * n, 1, st_);
                    shared_q8 = q8_;
                }
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
                if (q8_il_ && n >= 2 && n <= 4 && w.n_out >= 4096 && (n_in % 256) == 0 &&
                    kernels::native_mmvq_il_supported((int) w.type, n, w.n_out)) {
                    if (!shared_il) {
                        kernels::native_q8_1_interleave(shared_q8, q8_il_, n_in, n, st_);
                        shared_il = true;
                    }
                    kernels::native_mmvq_il((int) w.type, w.p, shared_q8, q8_il_, ys[i], n_in, w.n_out, n, st_);
                    continue;
                }
#endif
                lin(w, x, ys[i], n, shared_q8);
            } else {
                lin(w, x, ys[i], n);
            }
        }
        return;
    }
    const int n_in = ws[0]->n_in;
    bool done[16] = {};
    // 1. BF16 weights: convert x -> bf16_x_ once for all BF16 projections in the group.
    if (use_bf16_group && bf16_x_ && (size_t) n * (size_t) n_in <= bf16_x_max_) {
        bool converted = false;
        for (int i = 0; i < count && i < 16; ++i) {
            const Dev& w = *ws[i];
            if (w.type == kTypeBF16 && w.n_in == n_in) {
                if (!converted) {
                    f32_to_bf16(x, bf16_x_, (size_t) n * (size_t) n_in, st_);
                    converted = true;
                }
                gemm_bf16(blas_, (const uint16_t*) w.p, bf16_x_, ys[i], w.n_in, w.n_out, w.n_out, n);
                done[i] = true;
            }
        }
    }
    // 2. Quantized MMQ weights: share mqx_ across all projections sharing the same MMQ Q8_1 layout class
    //    (e.g. Q8_0, Q6_K, Q3_K, IQ3_S, IQ3_XXS, IQ4_XS all share D4; Q4_K, Q5_K share DS4).
    if (use_mmq_group) {
        for (int i = 0; i < count && i < 16; ++i) {
            if (done[i]) continue;
            const Dev& wi = *ws[i];
            if (wi.type == kTypeF32 || wi.type == kTypeBF16 || wi.n_in != n_in) continue;
            if (!Mmq::fits((int) wi.type, wi.n_out, wi.n_in)) continue;
            const int ty = (int) wi.type;
            const int lay = Mmq::q8_layout(ty);
            const bool guard = half_sum_guard_ && Mmq::half_sums(ty);
            float* xs = const_cast<float*>(x);
            if (guard) guard_half_sums(xs, n_in, n_in, n, hf_, st_);
            Mmq::quantize(x, nullptr, mqx_, ty, n_in, n_in, n, st_);
            if (guard) scale_rows(xs, n_in, n_in, n, nullptr, hf_, false, st_);
            for (int j = i; j < count && j < 16; ++j) {
                if (done[j]) continue;
                const Dev& wj = *ws[j];
                if (wj.type == kTypeF32 || wj.type == kTypeBF16 || wj.n_in != n_in) continue;
                const int tj = (int) wj.type;
                if (Mmq::q8_layout(tj) == lay && Mmq::fits(tj, wj.n_out, wj.n_in)) {
                    mmq_->mul(wj.p, tj, wj.n_out, wj.n_in, 0, 1, mqx_, nullptr, nullptr, n, n, ys[j], wj.n_out, st_);
                    if (guard) scale_rows(ys[j], wj.n_out, wj.n_out, n, nullptr, hf_, false, st_);
                    done[j] = true;
                }
            }
        }
    }
    for (int i = 0; i < count; ++i)
        if (i >= 16 || !done[i]) lin(*ws[i], x, ys[i], n);
}

bool Engine::layer_all_cached(int il_at) const {
    if (il_at < 0 || il_at >= n_layer_) return false;
    const Layer& L_at = layers_[(size_t) il_at];
    if (!L_at.moe) return true;
    const Layer& L = layers_[(size_t) expert_layer(il_at)];
    if (L.slot.empty()) return false;
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) return false;
    return true;
}

void Engine::router_scores(const Layer& L, int n) { lin(L.gate_inp, xn_, rl_, n, xq_); }

bool Engine::batched(const Layer& L, int n) const {
    // an f32rows layer from 64 tokens: under that the CPU, which reads an expert once for the window's tokens, was
    // as fast or faster than copying every routed expert to the card (35 tokens 50-53 against 47-49 tok/s)
    constexpr int kF32RowsMin = 64;
    // High-top-k no-gate MoE (NemoChonk: 22 experts/tok): 16 tokens already activates 352 expert rows (~220 experts),
    // so GPU batched MMQ + ping-pong staging beats CPU moe() from n >= 16 while decode windows (<= 8) stay on moe().
    const int min_stage = (L.no_gate && opt_.stage_rows == kStageRows) ? 16 : opt_.stage_rows;
    return mmq_ && ((L.mmq && n >= min_stage) ||
                    (L.f32rows && n >= std::max({opt_.stage_rows, kStageRows, kF32RowsMin})));
}

double Engine::prof_sync(void* stream) {
    ck(cudaStreamSynchronize(cs(stream)), "prof");
    return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}

bool Engine::card_expert_type(int t) const { return kernels::native_mmvq_supported(t) || (nvfp4_experts_ && t == 40); }

int Engine::card_rows() const { return std::max(kSumRows, opt_.window * n_used_); }

// The router's scores, and the copies of them and of the experts' input to the host.
void Engine::moe_router(const Layer& L, int n) {
    router_scores(L, n);
    copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * moe_dim(), st_);
    if (prefetch_k_ <= 0 || block_pass_ || n > 16) return;
    size_t part = 0;
    for (size_t q = 0; q < 8; ++q)
        if (ev_ == ev_row_[q]) part = q;
    const size_t ne = (size_t) n_expert_;
    // the next MoE layer's router on this layer's input, for pool_ahead()
    int j = (int) (&L - layers_.data()) + 1;
    while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
    if (j >= n_layer_) return;
    float* d = ahead_dev_ + part * 16 * ne;
    lin(layers_[(size_t) j].gate_inp, router_input(), d, n, router_has_q8() ? xq_ : nullptr);
    ck(cudaMemcpyAsync(h_ahead_ + part * 16 * ne, d, (size_t) n * ne * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "read ahead");
}

// Layer j's likeliest prefetch_k_ experts of each of n tokens, as moe_router() guessed them before ev_: those the CPU
// would read from the files get a slot now, and pool_threads_ read them while this layer is computed, every token's
// best guess first, then every token's second, and so on.  A slot read ahead is held through the calls up to its
// layer's (a window's halves are a call each): held for the next call alone, it could go to the other half's misses
// before its own half came to it.  It is on trial: one its layer does not use goes when the clock comes to it.
void Engine::pool_ahead(int j, int n, size_t part, int k) {
    const Layer& L = layers_[(size_t) j];
    const size_t ne = (size_t) n_expert_;
    k = std::min(k, 24);
    n = std::min(n, 16);
    const bool cb_on = opt_.cache_bias > 0.f &&
                       std::any_of(L.slot.begin(), L.slot.end(), [](const uint8_t* s) { return !s; });
    const float sc = cb_on ? route_logit_scale() : 1.f;
    const CacheBias cb{L.slot.data(), opt_.cache_bias};
    int32_t top[16][24];
    int m[16];
    if (no_gate_ && n_used_ <= 24) {
        // Use the architecture's actual router (including learned probs_b bias + sigmoid + cache_bias) for accurate prefetch!
        float dummy_w[24];
        float* tmp = route_tmp_.data();
        for (int r = 0; r < n; ++r) {
            const float* g = h_ahead_ + part * 16 * ne + (size_t) r * ne;
            route(j, g, -1, top[r], dummy_w, tmp, cb_on ? &cb : nullptr);
            m[r] = std::min(k, n_used_);
        }
    } else {
        for (int r = 0; r < n; ++r) {
            // the k best in one pass: a sort of all of them was a fifth of a millisecond a token on the laptop
            const float* g = h_ahead_ + part * 16 * ne + (size_t) r * ne;
            int32_t* t = top[r];
            float best[24];
            m[r] = 0;
            for (int e = 0; e < (int) ne; ++e) {
                const float s = cb_on ? (g[e] * sc + (L.slot[(size_t) e] ? opt_.cache_bias : 0.f)) : g[e];
                if (m[r] == k && s <= best[k - 1]) continue;
                int at = m[r] < k ? m[r]++ : k - 1;
                for (; at > 0 && best[at - 1] < s; --at) best[at] = best[at - 1], t[at] = t[at - 1];
                best[at] = s;
                t[at] = e;
            }
        }
    }
    for (int q = 0; q < k; ++q)
        for (int r = 0; r < n; ++r) {
            if (q >= m[r]) continue;
            const size_t e = (size_t) top[r][q], x = (size_t) j * ne + e;
            if (L.slot[e] || is_kept_warm(x) || pool_of_[x] >= 0) continue;
            const size_t v = pool_victim(j);
            if (v == SIZE_MAX) return;   // no slot to spare; what was queued is still read
            if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
            pool_who_[v] = (int64_t) x;
            pool_of_[x] = (int32_t) v;
            pool_tick_[v] = pool_now_ + 4;
            pool_queue(L, e, (int32_t) v, false);
        }
}

int Engine::first_moe_layer() const {
    int il = 0;
    while (il < n_layer_ && !layers_[(size_t) il].moe) ++il;
    return il;
}

// The CPU's experts this process keeps in its working set, by (layer, expert): the most used lately, then by the
// profile's and this run's counts, as many as Options::ram_experts_mib holds past pool_; every one without a budget.
// The card's are none of them.
std::vector<uint8_t> Engine::ram_keep(const std::vector<float>* lately) const {
    const size_t ne = (size_t) n_expert_;
    std::vector<uint8_t> keep(layers_.size() * ne, 1);
    if (opt_.ram_experts_mib < 0) return keep;
    std::fill(keep.begin(), keep.end(), 0);
    struct Cand {
        float recent;
        int64_t used;
        size_t i;
    };
    std::vector<Cand> cands;
    for (size_t il = 0; il < layers_.size(); ++il) {
        if (!layers_[il].moe || !owns_experts(il)) continue;
        for (size_t e = 0; e < ne; ++e) {
            const size_t i = il * ne + e;
            if (layers_[il].slot[e]) continue;
            cands.push_back({lately ? (*lately)[i] : recent_.empty() ? 0.f : recent_[i],
                             (prior_.empty() ? 0 : prior_[i]) + use_[i], i});
        }
    }
    std::sort(cands.begin(), cands.end(), [ne](const Cand& a, const Cand& b) {
        if (a.recent != b.recent) return a.recent > b.recent;
        if (a.used != b.used) return a.used > b.used;
        const size_t ea = a.i % ne, eb = b.i % ne;
        return ea != eb ? ea < eb : (a.i / ne) < (b.i / ne);
    });
    size_t room = (size_t) opt_.ram_experts_mib << 20;
    room -= std::min(room, pool_bytes_);
    for (const Cand& c : cands) {
        size_t bytes = 0;
        expert_bytes(layers_[c.i / ne], 0, 1, [&](const uint8_t*, size_t n) { bytes += n; });
        if (bytes > room) break;
        room -= bytes;
        keep[c.i] = 1;
    }
    return keep;
}

// After a long prompt (with pool_reseed()): kept_ by the prompt's own uses, then the counts.  The pages of the
// experts that leave it go, and those that come in are read into the working set, by the read threads.
void Engine::rekeep() {
    if (opt_.ram_experts_mib >= 0 && pool_bytes_ >= ((size_t) opt_.ram_experts_mib << 20)) return;
    std::vector<uint8_t> was = ram_keep(&prompt_use_);
    {
        std::lock_guard<std::mutex> l(swap_m_);   // the follower looks at it (follow_loop())
        kept_.swap(was);
    }
    // The page work goes to the read threads behind their reads, in pieces of 4 MiB, and the answer starts at once:
    // its first call waited for it.  An expert of the new kept_ that a call meets first is faulted in by it.
    static constexpr size_t kPiece = size_t(4) << 20;
    std::vector<PoolJob> jobs;
    const auto as = [&jobs](int32_t k) {
        return [&jobs, k](const uint8_t* p, size_t n) {
            for (size_t at = 0; at < n; at += kPiece) jobs.push_back({nullptr, p + at, std::min(kPiece, n - at), k});
        };
    };
    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        if (!L.moe || !owns_experts(il)) continue;
        const uint8_t* a = was.data() + il * (size_t) n_expert_;
        const uint8_t* b = kept_.data() + il * (size_t) n_expert_;
        if (kept_warm_) {
            for (int e = 0; e < n_expert_; ++e)
                if (a[e] != b[e]) kept_warm_[il * (size_t) n_expert_ + (size_t) e].store(0, std::memory_order_release);
        }
        expert_runs(L, n_expert_, [&](int e) { return a[e] && !b[e] && !L.slot[(size_t) e]; }, as(kDrop));
        expert_runs(L, n_expert_, [&](int e) { return !a[e] && b[e] && !L.slot[(size_t) e]; }, as(kTouch));
    }
    {
        std::lock_guard<std::mutex> l(pool_m_);
        pool_pages_.insert(pool_pages_.end(), jobs.begin(), jobs.end());
        pool_n_.fetch_add((int) jobs.size(), std::memory_order_release);
    }
    pool_cv_.notify_all();
}

// After the load: the slots take the experts the profile has used most of those outside kept_ and the card, read
// on every CPU thread, so that the first answer finds them.
void Engine::pool_fill() {
    const size_t ne = (size_t) n_expert_;
    std::vector<std::pair<int64_t, size_t>> cands;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].moe && owns_experts(il))
            for (size_t e = 0; e < ne; ++e)
                if (!layers_[il].slot[e] && !kept_[il * ne + e])
                    cands.push_back({prior_.empty() ? 0 : prior_[il * ne + e], il * ne + e});
    // Spread ties round-robin across layers (by expert id, then layer id) so every MoE layer starts with balanced
    // RAM pool residency (critical for both decode hit rate and balanced Round-0 pre-stage overlap across all layers).
    std::sort(cands.begin(), cands.end(), [ne](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        const size_t ea = a.second % ne, eb = b.second % ne;
        return ea != eb ? ea < eb : (a.second / ne) < (b.second / ne);
    });
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    std::vector<size_t> next;   // by size: the next slot to fill
    for (const PoolSize& z : pool_sizes_) next.push_back(z.first);
    for (const auto& cand : cands) {
        const size_t x = cand.second, c = pool_size_of_[x / ne], k = next[c];
        PoolSize& z = pool_sizes_[c];
        if (k == z.first + z.n) continue;
        ++next[c];
        if (pool_who_[k] >= 0) pool_of_[(size_t) pool_who_[k]] = -1;
        pool_who_[k] = (int64_t) x;
        pool_of_[x] = (int32_t) k;
        pool_prot_[k] = (!prior_.empty() || !no_gate_) && (k - z.first < z.prot_max);
        fills.push_back({x, {x % ne, (int32_t) k, false}});
    }
    // Sort disk reads in ascending (layer, expert) file-offset order so NVMe streams sequentially instead of seeking
    // across all MoE layers when filling the RAM pool at load time.
    std::sort(fills.begin(), fills.end(), [](const Fill& a, const Fill& b) { return a.x < b.x; });
    workers_->run((int) fills.size(), [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (const Fill& f : fills)
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
}

// After a prompt of 4,096 tokens or more, at the answer's first call: the held part of each size of slot (prot_max)
// takes the experts the prompt used most, read on every CPU thread; the slots of experts it used less give way.
// The answer to a new document routes to its experts, not to the last answer's: after a 32K prompt the slots
// missed 4.5 experts a token, and waiting for them was the CPU's whole extra time.
void Engine::pool_reseed() {
    const Clock::time_point t_reseed = Clock::now();
    prompt_rows_ = 0;
    const size_t ne = (size_t) n_expert_;
    std::vector<std::pair<float, size_t>> cands;
    for (size_t il = 0; il < layers_.size(); ++il)
        if (layers_[il].moe && owns_experts(il))
            for (size_t e = 0; e < ne; ++e) {
                const size_t x = il * ne + e;
                const float r = recent_.empty() ? 0.f : recent_[x];
                if (!layers_[il].slot[e] && !kept_[x] && (prompt_use_[x] > 0.f || r > 0.f))
                    // Preserve warm decode experts (recent_) alongside prompt experts so a code prompt does not
                    // evict warm assistant-prose experts from RAM pool_.
                    cands.push_back({prompt_use_[x] + r * 500.f, x});
            }
    std::fill(prompt_use_.begin(), prompt_use_.end(), 0.f);
    size_t held = 0;
    for (const PoolSize& z : pool_sizes_) held += z.prot_max;
    const size_t want = std::min(cands.size(), held);
    std::partial_sort(cands.begin(), cands.begin() + (ptrdiff_t) want, cands.end(), std::greater<>());
    std::vector<uint8_t> wanted(layers_.size() * ne, 0);
    for (size_t k = 0; k < want; ++k) wanted[cands[k].second] = 1;
    // by size: the slots that may take them, the last one first, and how many more may be held
    std::vector<std::vector<size_t>> free(pool_sizes_.size());
    std::vector<size_t> room;
    for (size_t c = 0; c < pool_sizes_.size(); ++c) {
        const PoolSize& z = pool_sizes_[c];
        room.push_back(z.prot_max);
        for (size_t v = z.first + z.n; v-- > z.first;)
            if (!pool_pin_[v] && pool_state_[v].load(std::memory_order_acquire) != 1 &&
                (pool_who_[v] < 0 || !wanted[(size_t) pool_who_[v]]))
                free[c].push_back(v);
    }
    struct Fill {
        size_t x;
        PoolRead r;
    };
    std::vector<Fill> fills;
    for (size_t k = 0; k < want; ++k) {
        const size_t x = cands[k].second, c = pool_size_of_[x / ne];
        if (room[c] == 0) continue;
        --room[c];
        if (pool_of_[x] >= 0) {
            pool_prot_[(size_t) pool_of_[x]] = 1;
            continue;
        }
        if (free[c].empty()) continue;
        const size_t v = free[c].back();
        free[c].pop_back();
        if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
        pool_who_[v] = (int64_t) x;
        pool_of_[x] = (int32_t) v;
        pool_prot_[v] = 1;
        pool_tick_[v] = pool_ref_[v] = 0;
        fills.push_back({x, {x % ne, (int32_t) v, false}});
    }
    // When no_gate_ holds a large private RAM pool_, keep synchronous reseed fills bounded (<= 256) so token 1
    // after a 4K+ prompt starts fast, and stream any additional hot experts asynchronously on pool_threads_.
    const size_t max_sync = (no_gate_ && opt_.ram_experts_mib > 0 &&
                             pool_bytes_ * 2 >= ((size_t) opt_.ram_experts_mib << 20))
                                ? size_t(256)
                                : SIZE_MAX;
    const size_t n_sync = std::min(fills.size(), max_sync);
    workers_->run((int) n_sync, [&](int t) { pool_read(layers_[fills[(size_t) t].x / ne], fills[(size_t) t].r); });
    for (size_t t = 0; t < n_sync; ++t) {
        const Fill& f = fills[t];
        if (!f.r.ok) {
            pool_of_[f.x] = -1;
            pool_who_[(size_t) f.r.s] = -1;
            pool_prot_[(size_t) f.r.s] = 0;
        }
    }
    const size_t n_async_end = std::min(fills.size(), n_sync + size_t(256));
    for (size_t t = n_sync; t < n_async_end; ++t) {
        const Fill& f = fills[t];
        pool_queue(layers_[f.x / ne], f.r.e, f.r.s, false);
    }
    for (size_t t = n_async_end; t < fills.size(); ++t) {
        const Fill& f = fills[t];
        pool_of_[f.x] = -1;
        pool_who_[(size_t) f.r.s] = -1;
        pool_prot_[(size_t) f.r.s] = 0;
    }
    for (PoolSize& z : pool_sizes_)
        z.nprot = (size_t) std::count(pool_prot_.begin() + (ptrdiff_t) z.first,
                                      pool_prot_.begin() + (ptrdiff_t) (z.first + z.n), 1);
    if (const char* vp = std::getenv("STRATA_POLY_PROFILE"); vp && vp[0] != '0')
        std::fprintf(stderr, "strata-poly: pool_reseed fills=%zu in %.1f ms\n", fills.size(), ms_since(t_reseed));
}

uint8_t* Engine::pool_at(size_t v) const {
    size_t c = 0;
    while (v >= pool_sizes_[c].first + pool_sizes_[c].n) ++c;
    return pool_.get() + pool_sizes_[c].at + (v - pool_sizes_[c].first) * pool_sizes_[c].bytes;
}

// The slot of layer il's size that p is in, or SIZE_MAX: p is in the mapping.
size_t Engine::pool_slot_of(int il, const uint8_t* p) const {
    const PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    const uintptr_t a = (uintptr_t) pool_.get() + z.at, q = (uintptr_t) p;
    if (q < a || q >= a + z.n * z.bytes) return SIZE_MAX;
    return z.first + (size_t) (q - a) / z.bytes;
}

// The slot of layer il's size that the next expert takes: the hand of that size's clock goes past those this call or
// the next one holds, that are being read or that an upload copies, and past the held ones (pool_prot_), clearing
// the mark of those used since it last came by and putting the others back on trial while too many are held.  It
// takes the first trial slot.  A search of every slot for the least lately used one was a few million comparisons a
// step on the thread that computes the CPU's experts.  SIZE_MAX: none after three rounds.
size_t Engine::pool_victim(int il) {
    PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
    for (size_t k = 0; k < 3 * z.n; ++k) {
        const size_t v = z.first + z.hand++ % z.n;
        if (pool_tick_[v] >= pool_now_ || pool_pin_[v] || pool_state_[v].load(std::memory_order_acquire) == 1)
            continue;
        if (pool_prot_[v]) {
            if (pool_ref_[v]) {
                pool_ref_[v] = 0;
            } else if (z.nprot > z.prot_max) {
                pool_prot_[v] = 0;
                --z.nprot;
            }
            continue;
        }
        return v;
    }
    return SIZE_MAX;
}

void Engine::pool_run(const PoolJob& job) {
    if (job.s < 0) {   // the pages of an expert that changed places in kept_ (follow_loop()): read in, or let go
        if (job.s == kTouch) touch_pages(job.src, job.n);
        else drop_pages(job.src, job.n);
        return;
    }
    const size_t v = (size_t) job.s;
    if (!read_file(job.dst, job.src, job.n)) pool_failed_[v].store(1, std::memory_order_relaxed);
    if (pool_pending_[v].fetch_sub(1, std::memory_order_acq_rel) == 1)   // its last piece
        pool_state_[v].store(pool_failed_[v].load(std::memory_order_relaxed) ? 2 : 0, std::memory_order_release);
}

// A read thread without a job spins 2 ms before it sleeps: an answer queues reads every layer, a fraction of a
// millisecond apart.
void Engine::pool_loop() {
    for (;;) {
        const Clock::time_point t0 = Clock::now();
        while (pool_n_.load(std::memory_order_acquire) == 0 && Clock::now() - t0 < std::chrono::milliseconds(2))
            _mm_pause();
        PoolJob job;
        {
            std::unique_lock<std::mutex> l(pool_m_);
            pool_cv_.wait(l, [&] { return pool_quit_ || !pool_jobs_.empty() || !pool_pages_.empty(); });
            if (pool_quit_) return;
            std::deque<PoolJob>& q = pool_jobs_.empty() ? pool_pages_ : pool_jobs_;
            job = q.front();
            q.pop_front();
            pool_n_.fetch_sub(1, std::memory_order_relaxed);
        }
        pool_run(job);
    }
}

// A thread that waits for a read takes the first piece queued (those of the reads a call waits for are first);
// false when none is.  Spinning, the CPU's threads left a call's few late experts to the read threads alone.
bool Engine::pool_help() {
    PoolJob job;
    {
        std::lock_guard<std::mutex> l(pool_m_);
        if (pool_jobs_.empty()) return false;
        job = pool_jobs_.front();
        pool_jobs_.pop_front();
        pool_n_.fetch_sub(1, std::memory_order_relaxed);
    }
    pool_run(job);
    return true;
}

// Expert e of L into slot s by the read threads, in pieces of 256 KiB: ahead of what is queued with `first`, for a
// call that is about to compute it.  The threads that wait for it share its pieces; in pieces of 64 KiB a piece took
// 89 to 109 us on the laptop while the others read (one of 256 KiB 143 to 154), and the call waited longer.
void Engine::pool_queue(const Layer& L, size_t e, int32_t s, bool first) {
    constexpr int kMost = 64;
    uint8_t* p = pool_at((size_t) s);
    const std::pair<uint8_t*, const uint8_t*> part[3] = {{p, L.exp_gate + e * L.gu_stride},
                                                         {p + L.gu_bytes, L.u_bytes > 0 ? L.exp_up + e * L.u_stride : nullptr},
                                                         {p + L.gu2(), L.exp_down + e * L.d_bytes}};
    const size_t bytes[3] = {L.gu_bytes, L.u_bytes, L.d_bytes};
    // pieces of the larger experts grow so that each matrix takes at most a third of jobs
    const size_t most = (std::max({bytes[0], bytes[1], bytes[2]}) + kMost / 3 - 1) / (kMost / 3);
    const size_t min_piece = L.no_gate ? (size_t(2) << 20) : (size_t(256) << 10);
    const size_t piece = std::max(min_piece, (most + 4095) / 4096 * 4096);
    PoolJob jobs[kMost];
    int n = 0;
    for (int k = 0; k < 3; ++k)
        for (size_t at = 0; at < bytes[k]; at += piece)
            jobs[n++] = {part[k].first + at, part[k].second + at, std::min(piece, bytes[k] - at), s};
    pool_failed_[(size_t) s].store(0, std::memory_order_relaxed);
    pool_pending_[(size_t) s].store(n, std::memory_order_relaxed);
    pool_state_[(size_t) s].store(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> l(pool_m_);
        if (first) pool_jobs_.insert(pool_jobs_.begin(), jobs, jobs + n);
        else pool_jobs_.insert(pool_jobs_.end(), jobs, jobs + n);
        pool_n_.fetch_add(n, std::memory_order_release);
    }
    pool_cv_.notify_all();
}

// Options::cache_bias is applied directly inside Engine::route(..., const CacheBias*).

// The call's experts from pool_'s slots.  One not there takes the slot pool_victim() gives and goes on
// pool_reads_, which moe() hands the read threads ahead of everything else.
void Engine::pool_take(const Layer& L, int il, CpuExpert* host, int n) {
    const size_t ne = (size_t) n_expert_;
    ++pool_now_;
    pool_reads_.clear();
    for (int i = 0; i < n; ++i) {
        const size_t e = (size_t) (host[i].gate - L.exp_gate) / L.gu_stride;
        if (is_kept_warm((size_t) il * ne + e)) {   // through the mapping
            if (willneed_mode() & 2) {
                willneed(host[i].gate, L.gu_bytes);
                if (L.u_bytes > 0) willneed(host[i].up, L.u_bytes);
                willneed(host[i].down, L.d_bytes);
            }
            continue;
        }
        int32_t& s = pool_of_[(size_t) il * ne + e];
        if (s >= 0 && !pool_prot_[(size_t) s]) {   // used after it was read: held
            pool_prot_[(size_t) s] = 1;
            ++pool_sizes_[pool_size_of_[(size_t) il]].nprot;
        }
        if (s < 0) {
            const size_t v = pool_victim(il);
            if (v == SIZE_MAX) continue;   // every slot held by this call or the next: the mapping, then
            if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
            pool_who_[v] = (int64_t) ((size_t) il * ne + e);
            s = (int32_t) v;
            pool_reads_.push_back({e, s, false});
        }
        pool_tick_[(size_t) s] = pool_now_;
        pool_ref_[(size_t) s] = 1;
        uint8_t* p = pool_at((size_t) s);
        host[i].gate = p;
        host[i].up = L.u_bytes > 0 ? p + L.gu_bytes : nullptr;
        host[i].down = p + L.gu2();
    }
}

// Expert e of layer il's bytes in its pool_ slot, or nullptr: none, or still being read.
const uint8_t* Engine::pool_has(int il, int e) const {
    const int32_t v = pool_ ? pool_of_[(size_t) il * n_expert_ + (size_t) e] : -1;
    if (v < 0 || pool_state_[(size_t) v].load(std::memory_order_acquire) != 0) return nullptr;
    return pool_at((size_t) v);
}

void Engine::pool_read(const Layer& L, PoolRead& r) {
    uint8_t* p = pool_at((size_t) r.s);
    r.ok = read_file(p, L.exp_gate + r.e * L.gu_stride, L.gu_bytes) &&
           (L.u_bytes == 0 || read_file(p + L.gu_bytes, L.exp_up + r.e * L.u_stride, L.u_bytes)) &&
           read_file(p + L.gu2(), L.exp_down + r.e * L.d_bytes, L.d_bytes);
}

// The routed experts of tokens that come a few at a time.  moe_router() is on its way, with ev_ behind it.  True
// when experts were computed on the CPU: their sum waits in h_cpu_ for moe_add().  `first` is run once, by the
// thread that hands the cached experts to the card and ahead of them.
bool Engine::moe(Layer& L_at, int il_at, int n, const std::function<void()>* first) {
    // The experts are expert_layer(il_at)'s (Inkling 2: a later pass's copy of a core layer computes with the first
    // pass's slots, counts, pool and staging); the family's hooks take the layer that runs, il_at.
    const int il = expert_layer(il_at);
    Layer& L = layers_[(size_t) il];
    (void) L_at;
    const int ed = moe_dim();
    const size_t e_row = (size_t) ed;
    Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    stats_.route_wait_ms += ms_since(t0);
    if (block_pass_) route_block(il_at, h_rl_, n);
    if (pool_ && prompt_rows_ >= 4096 && !block_pass_) {
        rekeep();
        pool_reseed();
    }
    if (prefetch_k_ > 0 && !block_pass_ && n <= 16) {   // as moe_router() asked for it
        size_t part = 0;
        for (size_t q = 0; q < 8; ++q)
            if (ev_ == ev_row_[q]) part = q;
        int j = il_at + 1;   // the layer that runs next, whose router moe_router() read ahead
        while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
        if (j < n_layer_) pool_ahead(expert_layer(j), n, part, prefetch_k_);
    }

    const float limit = clamp_exp_[(size_t) il];
    const size_t xq_row = kernels::native_q8_1_bytes(ed);
    bool any_host = false;
    const bool layer_bias = opt_.cache_bias > 0.f &&
                            std::any_of(L.slot.begin(), L.slot.end(), [](const uint8_t* s) { return !s; });
    const CacheBias cb{L.slot.data(), opt_.cache_bias};
    // A window's tokens together: the CPU reads an expert that several of them chose once.
    // On non-MMQ prefill fallback layers (n > kCpuRows, e.g. IQ1_M), process the entire chunk in one pass
    // so each uncached expert is read ONCE per chunk instead of n / kCpuRows (128x) times!
    const int step_rows = (!L.bf16_card && n > kCpuRows) ? n : kCpuRows;
    struct Cached {
        const uint8_t* slot;
        float w;
        int row;
        float s;   // the expert's gate|up scale (Layer::gu_scale; 1 where the layer has none)
    };
    std::vector<CpuExpert> host_vec;
    std::vector<Cached> cached_vec;
    std::vector<int32_t> host_e_vec, host_k_vec;
    std::vector<float> host_rel_vec;
    std::vector<uint8_t> late_vec;
    for (int at = 0; at < n; at += step_rows) {
        const int m = std::min(step_rows, n - at);
        const bool big = (m > kCpuRows);
        CpuExpert host_s[kCpuRows * kMaxUsed];
        Cached cached_s[kCpuRows * kMaxUsed];
        int32_t host_e_s[kCpuRows * kMaxUsed], host_k_s[kCpuRows * kMaxUsed];
        float host_rel_s[kCpuRows * kMaxUsed];
        if (big) {
            const size_t cap_b = (size_t) m * (size_t) n_used_;
            host_vec.resize(cap_b);
            cached_vec.resize(cap_b);
            host_e_vec.resize(cap_b);
            host_k_vec.resize(cap_b);
            host_rel_vec.resize(cap_b);
        }
        CpuExpert* host = big ? host_vec.data() : host_s;
        Cached* cached = big ? cached_vec.data() : cached_s;
        int32_t* host_e = big ? host_e_vec.data() : host_e_s;
        int32_t* host_k = big ? host_k_vec.data() : host_k_s;
        float* host_rel = big ? host_rel_vec.data() : host_rel_s;
        int n_host = 0, n_cached = 0;
        for (int t = 0; t < m; ++t) {
            int ids[kMaxUsed];
            float w[kMaxUsed];
            const float* scores = h_rl_ + (size_t) (at + t) * n_expert_;
            route(il_at, scores, tok_ ? tok_[at + t] : -1, ids, w, route_tmp_.data(), layer_bias ? &cb : nullptr);
            float w_all = 0.f;
            for (int k = 0; k < n_used_; ++k) w_all += w[k];
            for (int k = 0; k < n_used_; ++k) {
                // a block of guesses routed among fewer experts than a token takes: the rest weigh nothing
                if (block_pass_ && w[k] == 0.f) continue;
                host_rel[n_host] = w_all > 0.f ? w[k] / w_all : 1.f;
                const size_t e = (size_t) ids[k];
                // a block's guesses are not the answer's tokens: the cache is not filled by them
                if (!block_pass_) {
                    ++use_[(size_t) il * n_expert_ + e];
                    if (n_swap_ > 0) recent_[(size_t) il * n_expert_ + e] += 1.f;
                }
                if (const uint8_t* s = L.slot[e]) {
                    cached[n_cached++] = {s, w[k], at + t, L.gu_scale.empty() ? 1.f : L.gu_scale[e]};
                    continue;
                }
                host_e[n_host] = (int32_t) e;
                host_k[n_host] = k;
                host[n_host] = {L.exp_gate + e * L.gu_stride, L.u_bytes > 0 ? L.exp_up + e * L.u_stride : nullptr,
                                L.exp_down + e * L.d_bytes, w[k], t};
                if (!L.gu_scale.empty()) host[n_host].gu_scale = L.gu_scale[e];
                ++n_host;
            }
        }
        // Strata's STRATA_ROUTE_TAIL_SKIP: an expert outside VRAM that every token here ranks at tail_skip or later
        // adds little to any of them, so it is not computed.  The others keep the weights the router gave them.
        // Options::skip_weight in place of the places: one whose weight is under that share of its token's experts'
        // weight, for every token here.  It keeps an expert the router weighs high at any place, and leaves out one it
        // weighs low at any place, so for the same change of the answers it leaves out more (docs/BACKENDS.md).
        if (opt_.skip_weight > 0.f && n_host > 0) {
            std::vector<uint8_t> keep_e((size_t) n_expert_, 0);
            for (int i = 0; i < n_host; ++i)
                if (!(host_rel[i] < opt_.skip_weight)) keep_e[(size_t) host_e[i]] = 1;
            int kept = 0;
            for (int i = 0; i < n_host; ++i) {
                if (!keep_e[(size_t) host_e[i]]) ++stats_.tail_experts;
                else host[kept++] = host[i];
            }
            n_host = kept;
        } else if (opt_.tail_skip > 0 && n_host > 0) {
            std::vector<uint8_t> keep_e((size_t) n_expert_, 0);
            for (int i = 0; i < n_host; ++i)
                if (host_k[i] < opt_.tail_skip) keep_e[(size_t) host_e[i]] = 1;
            int kept = 0;
            for (int i = 0; i < n_host; ++i) {
                if (!keep_e[(size_t) host_e[i]]) ++stats_.tail_experts;
                else host[kept++] = host[i];
            }
            n_host = kept;
        }
        if (pool_) pool_take(L, il, host, n_host);
        stats_.gpu_experts += n_cached;
        stats_.cpu_experts += n_host;
        // The launches cost this thread more than they cost the card, so each one less counts.  The cached experts
        // go kSlots at a time, a launch a stage for all of them: gate and up, the activation, its quantization,
        // down.  Then one launch adds up to kSumRows of them into their tokens' rows, in the order they came.  A
        // format without a kernel for several matrices gets the four launches an expert.
        // Nothing else goes to the stream until the CPU experts are done, so one of their threads hands these to
        // the card meanwhile: on this thread they held the CPU experts up.
        const std::function<void()> launch = [&] {
            if (split_) cudaSetDevice(device_);   // one of the experts' threads, which every card's engine shares
            if (first && at == 0) (*first)();
            const size_t ff = (size_t) n_ff_exp_, q8_row = kernels::native_q8_1_bytes(n_ff_exp_);
            // the scratch holds rows_ experts' values, and a launch's down rows stay inside one add_scaled's kSumRows.
            // On CUDA, widen batching to kSlots (32) when the down projection uses the warp-slots fast path (n_ff_exp_ <= 640);
            // keep 8 on larger K-quant experts (e.g. Gemma 4 n_ff=704) to avoid delaying GPU/CPU overlap.
#if defined(STRATA_USE_HIP)
            const int most = kernels::native_mmvq_slots_wide() ? kSlots : 8;
#else
            const int most = (kernels::native_mmvq_slots_wide() && (n_ff_exp_ <= 640 || L.no_gate || n_host == 0)) ? kSlots : 8;
#endif
            const int per = rows_ >= most ? most : rows_ >= 8 ? 8 : 1;
            ScaledRows sum{};
            // H1: a bf16_card layer's cached experts take the rows as BF16, as the CPU's product takes them
            const bool bf = L.bf16_card;
            if (bf && n_cached > 0) {
                const size_t rows_here = (size_t) std::min(kCpuRows, n - at);   // this stretch's tokens
                ck(cudaMemcpyAsync(bx_, xn_ + (size_t) at * e_row, rows_here * e_row * sizeof(float),
                                   cudaMemcpyDeviceToDevice, cs(st_)),
                   "BF16 experts");
                round_bf16(bx_, rows_here * e_row, st_);
            }
            // Sort cached expert hits by expert slot pointer when multiple tokens are evaluated (n >= 2)
            // so cross-token duplicates land in the same `per`-sized slice and activate grouped MMVQ
            // (crucial for Gemma 4 where per = 8 and token-ordered hits had ng == m == 8).
            if (!bf && n_cached >= 2 && n >= 2) {
                std::stable_sort(cached, cached + n_cached,
                                 [](const Cached& a, const Cached& b) { return a.slot < b.slot; });
            }
            for (int i0 = 0; i0 < n_cached; i0 += per) {
                const int m = std::min(per, n_cached - i0);
                // Deduplicate repeated VRAM-cached experts across speculative verify tokens (m >= 2):
                // each unique expert weight matrix is loaded from VRAM ONCE for all tokens that hit it.
                bool use_grp = false;
                kernels::MmvqSlotsGrouped gu_grp{}, u_grp{}, d_grp{};
                if (!bf && m >= 2 && m <= kernels::MmvqSlotsGrouped::kMaxItems && n <= 255) {
                    const uint8_t* uniq[kernels::MmvqSlotsGrouped::kMaxGroups];
                    uint8_t cnt[kernels::MmvqSlotsGrouped::kMaxGroups] = {};
                    uint8_t grp_of[kernels::MmvqSlotsGrouped::kMaxItems];
                    int ng = 0;
                    for (int j = 0; j < m; ++j) {
                        const uint8_t* s = cached[i0 + j].slot;
                        int g = -1;
                        for (int k = 0; k < ng; ++k) {
                            if (uniq[k] == s) { g = k; break; }
                        }
                        if (g < 0) {
                            if (ng >= kernels::MmvqSlotsGrouped::kMaxGroups) { ng = m; break; }
                            g = ng++;
                            uniq[g] = s;
                        }
                        grp_of[j] = (uint8_t) g;
                        ++cnt[g];
                    }
#if defined(STRATA_USE_HIP)
                    // On lower-bandwidth APUs, grouped MMVQ wins once deduplication saves >= 25% weight reads.
                    const bool want_grp = ng * 4 <= m * 3;
#else
                    // On high-bandwidth CUDA GPUs, use >= 25% threshold for sub-warp MXFP4 (39) / NVFP4 (40) and >= 50% (2x)
                    // for K-quant / IQ formats so Gemma 4 & Qwen 3.6 keep fast multi-warp slots when hits are unique.
                    const bool want_grp =
                        (ng * 2 <= m) || (((int) L.gu_type == 39 || (int) L.gu_type == 40) && ng * 4 <= m * 3);
#endif
                    if (want_grp) {
                        use_grp = true;
                        gu_grp.n_groups = u_grp.n_groups = d_grp.n_groups = ng;
                        gu_grp.x_base = u_grp.x_base = xq_;
                        gu_grp.x_stride = u_grp.x_stride = xq_row;
                        const size_t gu_sy = L.no_gate ? ff : 2 * ff;
                        gu_grp.y_base = g_;
                        gu_grp.y_stride = gu_sy;
                        u_grp.y_base = g_ + ff;
                        u_grp.y_stride = gu_sy;
                        d_grp.x_base = q8_;
                        d_grp.x_stride = q8_row;
                        d_grp.y_base = d_;
                        d_grp.y_stride = e_row;
                        uint8_t cur_off[kernels::MmvqSlotsGrouped::kMaxGroups];
                        uint8_t acc = 0;
                        for (int g = 0; g < ng; ++g) {
                            gu_grp.w[g] = uniq[g];
                            u_grp.w[g] = uniq[g] + L.gu_bytes;
                            d_grp.w[g] = uniq[g] + L.gu2();
                            gu_grp.off[g] = u_grp.off[g] = d_grp.off[g] = acc;
                            cur_off[g] = acc;
                            acc = (uint8_t) (acc + cnt[g]);
                        }
                        gu_grp.off[ng] = u_grp.off[ng] = d_grp.off[ng] = acc;
                        for (int j = 0; j < m; ++j) {
                            const int p = cur_off[grp_of[j]]++;
                            gu_grp.x_idx[p] = u_grp.x_idx[p] = (uint8_t) cached[i0 + j].row;
                            gu_grp.y_idx[p] = u_grp.y_idx[p] = (uint8_t) j;
                            d_grp.x_idx[p] = (uint8_t) j;
                            d_grp.y_idx[p] = (uint8_t) ((i0 + j) % kSumRows);
                        }
                    }
                }
                const size_t gu_sy = L.no_gate ? ff : 2 * ff;
                kernels::MmvqSlots gate_up{}, up{}, down{};
                gate_up.lanes = up.lanes = down.lanes = true;
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    gate_up.w[j] = c.slot;
                    gate_up.x[j] = (const uint8_t*) xq_ + (size_t) c.row * xq_row;
                    gate_up.y[j] = g_ + (size_t) j * gu_sy;
                    up.w[j] = c.slot + L.gu_bytes;
                    up.x[j] = gate_up.x[j];
                    up.y[j] = gate_up.y[j] + ff;
                    down.w[j] = c.slot + L.gu2();
                    down.x[j] = (const uint8_t*) q8_ + (size_t) j * q8_row;
                    down.y[j] = d_ + (size_t) ((i0 + j) % kSumRows) * e_row;
                }
                // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
                const int gu_rows = (L.mixed() || L.no_gate) ? n_ff_exp_ : 2 * n_ff_exp_;
                if (bf) {   // H1: all m cached BF16 experts' gate|up in one launch
                    Bf16Slots bs{};
                    for (int j = 0; j < m; ++j) {
                        bs.w[j] = (const uint16_t*) gate_up.w[j];
                        bs.x[j] = bx_ + (size_t) (cached[i0 + j].row - at) * e_row;
                        bs.y[j] = gate_up.y[j];
                    }
                    gemv_bf16_warp_slots(bs, m, ed, gu_rows, st_);
                }
                const bool one =
                    !bf && ((use_grp && kernels::native_mmvq_slots_grouped((int) L.gu_type, gu_grp, ed, gu_rows, st_)) ||
                            (m > 1 && kernels::native_mmvq_slots((int) L.gu_type, gate_up, m, ed, gu_rows, st_)));
                for (int j = 0; j < m && !one && !bf; ++j)
                    kernels::native_mmvq((int) L.gu_type, gate_up.w[j], gate_up.x[j], gate_up.y[j], ed, gu_rows, 1,
                                         st_);
                if (L.mixed()) {
                    const bool one_u =
                        (use_grp && kernels::native_mmvq_slots_grouped((int) L.u_type, u_grp, ed, n_ff_exp_, st_)) ||
                        (m > 1 && kernels::native_mmvq_slots((int) L.u_type, up, m, ed, n_ff_exp_, st_));
                    for (int j = 0; j < m && !one_u; ++j)
                        kernels::native_mmvq((int) L.u_type, up.w[j], up.x[j], up.y[j], ed, n_ff_exp_, 1, st_);
                }
                const bool fuse_q8 = !bf && (n_ff_exp_ % 32) == 0;
                if (L.no_gate) {
                    if (fuse_q8) relu_sqr_clamp_q8(g_, nullptr, q8_, n_ff_exp_, m, relu_sqr_clamp_, st_);
                    else relu_sqr_clamp(g_, h_, (int64_t) m * n_ff_exp_, relu_sqr_clamp_, st_);
                } else if (situ_on_) {
                    // each expert's own scale, then SITU (fused with Q8_1 when not BF16; skip dead FP32 h_ writes)
                    ink::SituGroups sg{};
                    sg.n = m;
                    for (int j = 0; j <= m; ++j) sg.start[j] = j;
                    for (int j = 0; j < m; ++j) sg.scale[j] = cached[i0 + j].s;
                    ink::situ_rows(g_, fuse_q8 ? nullptr : h_, n_ff_exp_, m, sg, situ_.beta, situ_.linear_beta, st_,
                                   fuse_q8 ? q8_ : nullptr);
                } else if (gelu_) {
                    if (fuse_q8) geglu_rows_q8(g_, nullptr, q8_, n_ff_exp_, m, st_);
                    else geglu_rows(g_, h_, n_ff_exp_, m, st_);
                } else {
                    if (fuse_q8) swiglu_clamp_rows_q8(g_, nullptr, q8_, n_ff_exp_, m, limit, st_);
                    else swiglu_clamp_rows(g_, h_, n_ff_exp_, m, limit, st_);
                }
                if (bf) {   // H1: the activation as BF16, then all m down projections in one launch
                    round_bf16(h_, (size_t) m * ff, st_);
                    Bf16Slots bs{};
                    for (int j = 0; j < m; ++j) {
                        bs.w[j] = (const uint16_t*) down.w[j];
                        bs.x[j] = h_ + (size_t) j * ff;
                        bs.y[j] = down.y[j];
                    }
                    gemv_bf16_warp_slots(bs, m, n_ff_exp_, ed, st_);
                } else {
                    if (!fuse_q8) kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_, m, st_);
                    if (!((use_grp && kernels::native_mmvq_slots_grouped((int) L.d_type, d_grp, n_ff_exp_, ed, st_)) ||
                          (m > 1 && kernels::native_mmvq_slots((int) L.d_type, down, m, n_ff_exp_, ed, st_))))
                        for (int j = 0; j < m; ++j)
                            kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_exp_, ed,
                                                 1, st_);
                }
                for (int j = 0; j < m; ++j) {
                    const Cached& c = cached[i0 + j];
                    const int k = (i0 + j) % kSumRows;
                    sum.x[k] = down.y[j];
                    sum.acc[k] = fo_ + (size_t) c.row * e_row;
                    sum.w[k] = c.w;
                    if (k == kSumRows - 1 || i0 + j == n_cached - 1) add_scaled(sum, k + 1, ed, st_);
                }
            }
#if defined(STRATA_GPU_METAL)
            if (opt_.metal_optimize && n_host > 0)
                ck(gpu::metal::submit(static_cast<gpu::Stream>(st_)), "submitting cached experts");
#endif
        };

        // The next layer's router wait is what makes h_cpu_ free to write again.
        float* cpu = h_cpu_ + (size_t) at * e_row;
        if (n_host == 0) {
            launch();
            std::fill(cpu, cpu + (size_t) m * e_row, 0.f);
            continue;
        }
        any_host = true;
        t0 = Clock::now();
        const std::function<void()>* meanwhile = n_cached > 0 || (first && at == 0) ? &launch : nullptr;
        // The experts still being read (missed now, or read ahead and not there yet) are computed last, by
        // cpu_experts(), and the others meanwhile: read before them, a call's reads held its whole CPU part up.
        uint8_t late_s[kCpuRows * kMaxUsed];
        if (big) late_vec.resize((size_t) n_host);
        uint8_t* late = big ? late_vec.data() : late_s;
        bool any_late = false;
        stats_.disk_misses += (int64_t) pool_reads_.size();
        for (const PoolRead& r : pool_reads_) pool_queue(L, r.e, r.s, true);
        for (int i = 0; i < n_host && pool_; ++i) {
            const size_t v = pool_slot_of(il, host[i].gate);
            late[i] = v != SIZE_MAX && pool_state_[v].load(std::memory_order_acquire) != 0;
            any_late = any_late || late[i];
        }
        // A read that failed is made once more by one of the waiting threads, then through the mapping.
        const std::function<void(int)> wait = [&](int j) {
            const size_t v = pool_slot_of(il, host[j].gate);
            uint8_t st;
            while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {
                if (st == 2 && pool_state_[v].compare_exchange_strong(st, 3)) {
                    const size_t x = (size_t) pool_who_[v], e = x % (size_t) n_expert_;
                    PoolRead r{e, (int32_t) v, false};
                    pool_read(L, r);
                    if (!r.ok) {
                        uint8_t* p = pool_at(v);
                        std::memcpy(p, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                        if (L.u_bytes > 0) std::memcpy(p + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                        std::memcpy(p + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
                    }
                    pool_state_[v].store(0, std::memory_order_release);
                    break;
                }
                if (!pool_help()) std::this_thread::yield();
            }
        };
        cpu_experts(*workers_, host, n_host, m, (int) L.gu_type, (int) L.u_type, (int) L.d_type, ed, n_ff_exp_,
                    h_x_ + (size_t) at * e_row, limit, gelu_, cpu, meanwhile, any_late ? late : nullptr, &wait,
                    situ_on_ ? &situ_ : nullptr, L.no_gate, relu_sqr_clamp_);
        pool_reads_.clear();
        stats_.cpu_ms += ms_since(t0);
    }
    return any_host;
}

// The CPU's experts of n tokens into the routed experts' sum.
void Engine::moe_add(int n) { axpy(h_cpu_, 1.f, fo_, n * moe_dim(), true, st_); }

// With every routed expert in VRAM, a few tokens' experts are routed on the card and found there by its picks
// (moe_card()), so a layer never waits for the host.  The cache's slots go to the card again when they changed.
bool Engine::card_ready() const {
    if (all_cached()) return true;
    if (!card_partial_) return false;
    for (int il = lo_; il < hi_; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe || L.cpu_only || !owns_experts((size_t) il)) continue;
        for (int e = 0; e < n_expert_; ++e)
            if (!L.slot[(size_t) e]) return false;
    }
    return true;
}

bool Engine::layer_card_ready(int il_at) const {
    if (il_at < lo_ || il_at >= hi_) return false;
    const Layer& L_at = layers_[(size_t) il_at];
    if (!L_at.moe) return false;
    const Layer& L = layers_[(size_t) expert_layer(il_at)];
    if (L.cpu_only || L.bf16_card || L.slot.empty()) return false;
    if (all_cached()) return true;
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) return false;
    return true;
}

bool Engine::mostly_card_ready() const {
    if (all_cached()) return true;
    int moe_n = 0, ready_n = 0;
    for (int il = lo_; il < hi_; ++il) {
        if (!layers_[(size_t) il].moe) continue;
        ++moe_n;
        if (layer_card_ready(il)) ++ready_n;
    }
    return moe_n > 0 && ready_n * 4 >= moe_n * 3;
}

bool Engine::card_moe(int n) {
    if (!d_slots_ || n * n_used_ > card_rows() || opt_.dump) return false;
    bool any_ready = card_ready();
    if (!any_ready) {
        for (int il = lo_; il < hi_ && !any_ready; ++il) any_ready = layer_card_ready(il);
    }
    if (!any_ready) return false;
    bool same = h_slots_.size() == layers_.size() * (size_t) n_expert_;
    for (int il = lo_; il < (int) layers_.size() && same; ++il) {
        if (il >= hi_ && il < n_layer_) continue;
        const Layer& L = layers_[(size_t) il];
        for (int e = 0; e < n_expert_ && same && L.moe && !L.slot.empty(); ++e)
            same = h_slots_[(size_t) il * n_expert_ + e] == L.slot[(size_t) e];
    }
    if (!same) {
        h_slots_.assign(layers_.size() * (size_t) n_expert_, nullptr);
        for (int il = lo_; il < (int) layers_.size(); ++il) {
            if (il >= hi_ && il < n_layer_) continue;
            if (layers_[(size_t) il].moe && !layers_[(size_t) il].slot.empty())
                std::copy(layers_[(size_t) il].slot.begin(), layers_[(size_t) il].slot.end(),
                          h_slots_.begin() + (ptrdiff_t) il * n_expert_);
        }
        ck(cudaMemcpy(d_slots_, h_slots_.data(), h_slots_.size() * sizeof(void*), cudaMemcpyHostToDevice),
           "expert slots");
#if defined(STRATA_GPU_METAL)
        ck(gpu::metal::register_indirect(d_slots_, h_slots_.data(), h_slots_.size()), "expert dependencies");
#endif
    }
    return true;
}

// moe()'s launches for a few tokens whose experts are all in VRAM, with the card's picks for the host's: routed on
// the card, an expert's slot read from d_slots_ by its pick.  False, with nothing launched: this layer is routed
// on the host, or its formats have no kernel for picks on the card.
bool Engine::moe_card(Layer& L_at, int il_at, int n) {
    // The experts are expert_layer(il_at)'s (Inkling 2: a later pass's copy of a core layer computes with the first
    // pass's slots, counts, pool and staging); the family's hooks take the layer that runs, il_at.
    const int il = expert_layer(il_at);
    Layer& L = layers_[(size_t) il];
    // SITU takes each expert's gate|up scale from the card (Layer::gu_scale_dev)
    if (L.card == 0 || L.cpu_only || (situ_on_ && !L.gu_scale.empty() && !L.gu_scale_dev)) return false;
    if (!card_expert_type((int) L.gu_type) || !card_expert_type((int) L.u_type) || !card_expert_type((int) L.d_type) ||
        !kernels::native_mmvq_ids_supported((int) L.gu_type) || !kernels::native_mmvq_ids_supported((int) L.u_type) ||
        !kernels::native_mmvq_ids_supported((int) L.d_type) || !route_card(il_at, n, d_ids_, d_wts_)) {
        L.card = L_at.card = 0;
        return false;
    }
    // the layer that runs is what eval() asks to replay (the same layer, but for Inkling 2's later passes)
    L.card = L_at.card = 1;
    const int rr = n * n_used_;
    const int ed = moe_dim();
    const void* const* table = d_slots_ + (size_t) il * n_expert_;
    const size_t xq_row = kernels::native_q8_1_bytes(ed), ff = (size_t) n_ff_exp_;
    const size_t gu_sy = L.no_gate ? ff : 2 * ff;
    static const int grp_env = [] {
        const char* v = std::getenv("STRATA_MOE_CARD_GROUP");
        if (!v || !*v) return -1;
        return v[0] != '0' ? 1 : 0;
    }();
#if defined(STRATA_USE_HIP)
    const bool grp_on = grp_env != 0;
    const bool use_grp = grp_on && (n >= 3 || (n >= 2 && n_expert_ <= 128)) && rr <= 64 && d_grp_ != nullptr;
#else
    const bool use_grp = d_grp_ != nullptr && rr <= 64 &&
                         (grp_env == 1 ? (n >= 3 || (n >= 2 && n_expert_ <= 128))
                                       : (grp_env < 0 && ((n >= 6 && n_expert_ <= 128) ||
                                                          ((int) L.gu_type == 40 && n >= 4))));
#endif
    int32_t *g_exp = nullptr, *g_off = nullptr, *g_tok = nullptr, *g_row = nullptr, *g_n_uniq = nullptr;
    if (use_grp) {
        const int cap = card_rows();
        g_exp = d_grp_;
        g_off = g_exp + cap;
        g_tok = g_off + cap + 1;
        g_row = g_tok + cap;
        g_n_uniq = g_row + cap;
        kernels::native_group_ids(d_ids_, rr, n_used_, g_exp, g_off, g_tok, g_row, g_n_uniq, st_);
    }
    // a mixed layer's gate and up are each a matrix of n_ff rows of its own type, up's into the second half
    const int gu_rows = (L.mixed() || L.no_gate) ? n_ff_exp_ : 2 * n_ff_exp_;
    if (!(use_grp && kernels::native_mmvq_ids_grouped(
                         (int) L.gu_type,
                         kernels::MmvqIdsGrouped{table, g_exp, g_off, g_tok, g_row, g_n_uniq, 0, xq_, xq_row, g_,
                                                 gu_sy},
                         rr, ed, gu_rows, st_))) {
        const kernels::MmvqIds gate_up{table, d_ids_, 0, xq_, xq_row, n_used_, g_, gu_sy, true};
        kernels::native_mmvq_ids((int) L.gu_type, gate_up, rr, ed, gu_rows, st_);
    }
    if (L.mixed()) {
        if (!(use_grp && kernels::native_mmvq_ids_grouped(
                             (int) L.u_type,
                             kernels::MmvqIdsGrouped{table, g_exp, g_off, g_tok, g_row, g_n_uniq, L.gu_bytes, xq_,
                                                     xq_row, g_ + ff, 2 * ff},
                             rr, ed, n_ff_exp_, st_))) {
            const kernels::MmvqIds up{table, d_ids_, L.gu_bytes, xq_, xq_row, n_used_, g_ + ff, 2 * ff, true};
            kernels::native_mmvq_ids((int) L.u_type, up, rr, ed, n_ff_exp_, st_);
        }
    }
    const bool fuse_q8 = (n_ff_exp_ % 32) == 0;
    if (L.no_gate) {
        if (fuse_q8) relu_sqr_clamp_q8(g_, nullptr, q8_, n_ff_exp_, rr, relu_sqr_clamp_, st_);
        else relu_sqr_clamp(g_, h_, (int64_t) rr * n_ff_exp_, relu_sqr_clamp_, st_);
    } else if (situ_on_)
        ink::situ_rows_ids(g_, fuse_q8 ? nullptr : h_, n_ff_exp_, rr, d_ids_, L.gu_scale_dev, situ_.beta,
                           situ_.linear_beta, st_, fuse_q8 ? q8_ : nullptr);
    else if (gelu_) {
        if (fuse_q8) geglu_rows_q8(g_, nullptr, q8_, n_ff_exp_, rr, st_);
        else geglu_rows(g_, h_, n_ff_exp_, rr, st_);
    } else {
        if (fuse_q8) swiglu_clamp_rows_q8(g_, nullptr, q8_, n_ff_exp_, rr, clamp_exp_[(size_t) il], st_);
        else swiglu_clamp_rows(g_, h_, n_ff_exp_, rr, clamp_exp_[(size_t) il], st_);
    }
    if (!fuse_q8) kernels::native_quantize_q8_1(h_, q8_, n_ff_exp_ * rr, 1, st_);   // the rows back to back, as one vector
    const size_t q8_ff = kernels::native_q8_1_bytes(n_ff_exp_);
    if (!(use_grp && kernels::native_mmvq_ids_grouped(
                         (int) L.d_type,
                         kernels::MmvqIdsGrouped{table, g_exp, g_off, g_row, g_row, g_n_uniq, L.gu2(), q8_, q8_ff, d_,
                                                 (size_t) ed},
                         rr, n_ff_exp_, ed, st_))) {
        const kernels::MmvqIds down{table, d_ids_, L.gu2(), q8_, q8_ff, 1, d_, (size_t) ed, true};
        kernels::native_mmvq_ids((int) L.d_type, down, rr, n_ff_exp_, ed, st_);
    }
    moe_sum(d_, d_wts_, fo_, ed, n_used_, n, st_);
    return true;
}

// m experts from the mapped file into the staging buffer: gate and up of each back to back from the start, the
// downs after them.  The two pinned buffers take turns, so the workers fill one while the other uploads.  `alone`:
// stagers_ fill them, while the workers compute experts.
void Engine::stage(const Layer& L, const int32_t* experts, int m, void* stream, bool alone) {
    stage_to(stage_, L, experts, m, stream, alone);
}

void Engine::stage_to(uint8_t* dst_stage, const Layer& L, const int32_t* experts, int m, void* stream, bool alone,
                      const int32_t* pool_capture) {
    staged_il_ = -1;   // whatever the buffer held
    const size_t step = L.gu_step, down_at = pad((size_t) m * step);
    const int per = (int) (chunk_bytes_ / (step + L.d_bytes));
    for (int j0 = 0; j0 < m; j0 += per) {
        const size_t c = (size_t) std::min(per, m - j0);
        stage_turn_ ^= 1;
        uint8_t* h = h_stage_[stage_turn_];
        const cudaEvent_t left = (cudaEvent_t) ev_stage_[stage_turn_];
        ck(cudaEventSynchronize(left), "expert staging");
        // Under the RAM budget an expert outside kept_ comes from its pool_ slot, or else from the file, not the
        // mapping (read_file()).  Nothing takes a slot while a prompt batch is read.
        const int il = (int) (&L - layers_.data());
        const auto put = [&](void* dst, const void* src, size_t bytes) {
            if (stream_stage_) stage_copy_streaming(dst, src, bytes);
            else std::memcpy(dst, src, bytes);
        };
        const auto copy = [&](int i) {
            const size_t j = (size_t) i / 3, e = (size_t) experts[(size_t) j0 + j];
            const bool cap = pool_capture && pool_capture[e] >= 0;
            const uint8_t* in = cap ? nullptr : pool_has(il, (int) e);
            const bool mapped = !pool_ || is_kept_warm((size_t) il * n_expert_ + e);
            const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n, size_t at) {
                if (in) put(dst, in + at, n);
                else if (mapped || !read_file(dst, src, n)) put(dst, src, n);
            };
            if (i % 3 == 0) get(h + j * step, L.exp_gate + e * L.gu_stride, L.gu_bytes, 0);
            else if (i % 3 == 1) { if (L.u_bytes > 0) get(h + j * step + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes, L.gu_bytes); }
            else get(h + c * step + j * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes, L.gu2());
        };
        bool direct_ok = false;
        if (prompt_direct_) {
            const auto locate = [&](const uint8_t* src, size_t len, int& file, uint64_t& off) -> bool {
                for (size_t v = 0; v < views_.size(); ++v)
                    if (src >= views_[v].base && src + len <= views_[v].base + views_[v].bytes) {
                        file = (int) v;
                        off = (uint64_t) (src - views_[v].base);
                        return true;
                    }
                return false;
            };
            std::vector<DirectSpan> dspans;
            std::vector<size_t> ram_j;
            dspans.reserve(c * 3);
            ram_j.reserve(c);
            const bool fused_gu = L.gu_stride != L.gu_bytes && L.u_bytes == L.gu_bytes &&
                                  L.exp_up == L.exp_gate + L.gu_bytes;
            bool all_located = true;
            for (size_t j = 0; j < c && all_located; ++j) {
                const size_t e = (size_t) experts[(size_t) j0 + j];
                const bool cap = pool_capture && pool_capture[e] >= 0;
                const uint8_t* in = cap ? nullptr : pool_has(il, (int) e);
                const bool in_ram = in != nullptr || (pool_ && is_kept_warm((size_t) il * n_expert_ + e));
                if (in_ram) {
                    ram_j.push_back(j);
                    continue;
                }
                int fi = -1;
                uint64_t off = 0;
                if (fused_gu) {
                    all_located = locate(L.exp_gate + e * L.gu_stride, L.gu2(), fi, off);
                    if (all_located) dspans.push_back({fi, off, L.gu2(), h + j * step});
                } else {
                    all_located = locate(L.exp_gate + e * L.gu_stride, L.gu_bytes, fi, off);
                    if (all_located) dspans.push_back({fi, off, L.gu_bytes, h + j * step});
                    if (all_located && L.u_bytes > 0) {
                        all_located = locate(L.exp_up + e * L.u_stride, L.u_bytes, fi, off);
                        if (all_located) dspans.push_back({fi, off, L.u_bytes, h + j * step + L.gu_bytes});
                    }
                }
                if (all_located) {
                    all_located = locate(L.exp_down + e * L.d_bytes, L.d_bytes, fi, off);
                    if (all_located) dspans.push_back({fi, off, L.d_bytes, h + c * step + j * L.d_bytes});
                }
            }
            Workers& pool_w = alone ? *stagers_ : *workers_;
            const std::function<void(int, const std::function<void(int)>&)> par =
                [&](int cnt, const std::function<void(int)>& fn) { pool_w.run(cnt, fn); };
            const auto copy_ram_all = [&] {
                if (ram_j.empty()) return;
                const auto copy_ram = [&](int idx) {
                    const size_t j = ram_j[(size_t) idx / 3];
                    const size_t e = (size_t) experts[(size_t) j0 + j];
                    const bool cap = pool_capture && pool_capture[e] >= 0;
                    const uint8_t* in = cap ? nullptr : pool_has(il, (int) e);
                    if (idx % 3 == 0)
                        put(h + j * step, in ? in : L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    else if (idx % 3 == 1) {
                        if (L.u_bytes > 0)
                            put(h + j * step + L.gu_bytes, in ? in + L.gu_bytes : L.exp_up + e * L.u_stride, L.u_bytes);
                    } else
                        put(h + c * step + j * L.d_bytes, in ? in + L.gu2() : L.exp_down + e * L.d_bytes, L.d_bytes);
                };
                pool_w.run((int) (3 * ram_j.size()), copy_ram);
            };
            const std::function<void()> while_io = copy_ram_all;
            if (all_located && direct_reader_.read_batch(dspans.data(), dspans.size(), &par,
                                                         ram_j.empty() ? nullptr : &while_io)) {
                direct_ok = true;
            }
        }
        if (!direct_ok) {
            Workers& pool_w = alone ? *stagers_ : *workers_;
            if (L.u_bytes == 0) {
                // Skip empty up-slot tasks (i % 3 == 1) so all threads run 2*c full-parallel up/down reads.
                pool_w.run((int) (2 * c), [&](int i) {
                    const size_t j = (size_t) i / 2, e = (size_t) experts[(size_t) j0 + j];
                    const bool cap = pool_capture && pool_capture[e] >= 0;
                    const uint8_t* in = cap ? nullptr : pool_has(il, (int) e);
                    const bool mapped = !pool_ || is_kept_warm((size_t) il * n_expert_ + e);
                    const auto get = [&](uint8_t* dst, const uint8_t* src, size_t n, size_t at) {
                        if (in) put(dst, in + at, n);
                        else if (mapped || !read_file(dst, src, n)) put(dst, src, n);
                    };
                    if ((i & 1) == 0) get(h + j * step, L.exp_gate + e * L.gu_stride, L.gu_bytes, 0);
                    else get(h + c * step + j * L.d_bytes, L.exp_down + e * L.d_bytes, L.d_bytes, L.gu2());
                });
            } else {
                pool_w.run((int) (3 * c), copy);
            }
        }
        // Launch PCIe H2D DMA immediately, then overlap zero-I/O pool_cap CPU memcpy (both only READ h_stage_!).
        ck(cudaMemcpyAsync(dst_stage + (size_t) j0 * step, h, c * step, cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaMemcpyAsync(dst_stage + down_at + (size_t) j0 * L.d_bytes, h + c * step, c * L.d_bytes,
                           cudaMemcpyHostToDevice, cs(stream)),
           "expert staging");
        ck(cudaEventRecord(left, cs(stream)), "expert staging");
        if (pool_capture && pool_) {
            std::vector<size_t> cap_j;
            for (size_t j = 0; j < c; ++j)
                if (pool_capture[experts[(size_t) j0 + j]] >= 0) cap_j.push_back(j);
            if (!cap_j.empty()) {
                Workers& pool_w = alone ? *stagers_ : *workers_;
                pool_w.run((int) cap_j.size(), [&](int idx) {
                    const size_t j = cap_j[(size_t) idx];
                    const size_t e = (size_t) experts[(size_t) j0 + j];
                    const size_t v = (size_t) pool_capture[e];
                    uint8_t* dst = pool_at(v);
                    std::memcpy(dst, h + j * step, L.gu_bytes);
                    if (L.u_bytes > 0) std::memcpy(dst + L.gu_bytes, h + j * step + L.gu_bytes, L.u_bytes);
                    std::memcpy(dst + L.gu2(), h + c * step + j * L.d_bytes, L.d_bytes);
                    pool_state_[v].store(0, std::memory_order_release);
                });
            }
        }
    }
    ck(cudaMemsetAsync(dst_stage + down_at + (size_t) m * L.d_bytes, 0, kTail, cs(stream)), "expert staging");
}

// A MoE layer for a prompt batch: the experts on the GPU, by llama.cpp's MMQ.  A row is a token and one
// of the experts it routes to.  The rows are sorted by expert, the experts of the VRAM cache first; the other
// experts pass through the staging buffer, as many at a time as it holds.  A full batch starts the copy of
// L.ahead before it knows the routing, on a stream of its own, so the upload runs under the layer's attention.
// A call that copies only the experts it routes to leaves a share of them to the CPU, which computes them while
// the others are copied: the share that had the two take about as long (Options::cpu_share).
void Engine::moe_rows(Layer& L_at, int il_at, int n) {
    // The experts are expert_layer(il_at)'s (Inkling 2: a later pass's copy of a core layer computes with the first
    // pass's slots, counts, pool and staging); the family's hooks take the layer that runs, il_at.
    const int il = expert_layer(il_at);
    Layer& L = layers_[(size_t) il];
    (void) L_at;
    const int ed = moe_dim();
    const int rr = n * n_used_;
    const size_t cap = (size_t) rows_ * n_used_;
    const bool overlap_on = opt_.stage_overlap || L.no_gate;
    const bool ahead = !(L.no_gate && !shared_ahead_) && opt_.stage_ahead > 0 && (n >= opt_.stage_ahead || shared_ahead_);
    // the CPU may take some (below); not an f32rows layer's: the share follows measured times, and its answers moved
    // with which experts the CPU took (the card's take its rows as BF16, as the CPU does, but sum them in another order)
    const bool spare = !ahead && opt_.cpu_share != 0 && !all_cached() && !L.f32rows;
    // The layer's tables.  tok and place: a row's token, and its place among that token's experts.  bounds: each
    // expert's first row.  rel: the same for the experts of a staging round, counted from the round's first row.
    // w: the weight of each place.
    int32_t* tok = h_tab_;
    int32_t* place = tok + cap;
    int32_t* bounds = place + cap;
    int32_t* rel = bounds + n_expert_ + 1;
    float* w = (float*) (rel + 2 * n_expert_ + 2);
    int32_t* cb = (int32_t*) (w + cap);   // per class: the cached experts' first rows, in the order of the slots
    // STRATA_POLY_STAGED_TILES: per size class and round, the staged experts' first rows (tb), and the same counted
    // from the round's first row (tb + n_tile * tile_row)
    int32_t* tb = cb + kClasses * ((size_t) n_expert_ + 1);
    router_scores(L_at, n);
    const bool answer = windowed_ || n <= opt_.window;   // an answer's window through this path (--stage-rows), not a prompt batch
    const bool layer_bias = answer && opt_.cache_bias > 0.f &&
                            std::any_of(L.slot.begin(), L.slot.end(), [](const uint8_t* s) { return !s; });
    // Routed on the card, a batch hands the host its picks: the host took longer to route a batch of 1,024 tokens
    // than the card took for its experts.  Skip route_card() when an answer window applies --cache-bias.
    const bool on_card = !layer_bias && route_card(il_at, n, d_ids_, d_wts_);
    if (on_card) {
        copy2(d_ids_, h_ids_, rr, d_wts_, w, rr, st_);
        if (spare) copy2(xn_, h_x_, n * ed, nullptr, nullptr, 0, st_);
    } else if (spare) {
        copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * ed, st_);
    } else {
        ck(cudaMemcpyAsync(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "router");
    }
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");

    moe_shared(L_at, il_at, n);

    // read() takes a layer's calls one after the other, so the buffer may hold this layer's experts from the
    // call before (staged_).  The ones copied ahead do not depend on the routing and are this call's too.  A
    // later round is this call's only if it routes to the same experts, and waiting to see means nothing is
    // copied ahead meanwhile.  That pays when the card gets to the routing in under half the time the copy
    // ahead takes: most of that copy then holds the card up.
    //
    // A small call on its own copies only the experts it routes to.  With another launch's experts the batched
    // kernels would split its sums another way, so it cannot take what a call before it left.  In a read of
    // several calls it copies ahead as the others do, and the copy is theirs too.
    if (ahead) plan_ahead(L, il);
    const int n_ahead = ahead ? (int) L.ahead.size() : 0;
    // Under a freeze the staging decisions are the measured times', and those are the machine's, not the
    // request's: a frozen answer takes the staging as it finds it, which is what the first token saw.
    const bool mine = ahead && staged_il_ == il &&
                      (staged_ == L.ahead || (freeze_experts_ ? true : 2 * route_ms_ < ahead_ms_));
    const bool early = n_ahead > 0 && !mine;
    if (early) {
        const Clock::time_point t = Clock::now();
        // the buffer is free once the layer before has read it
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        stage(L, L.ahead.data(), n_ahead, up_);
        ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
        if (!freeze_experts_) {   // the measured times are the machine's, not the request's: keep them out of a freeze
            ahead_ms_ = ms_since(t);
            // out already: how long before is not known until a call waits for it
            route_ms_ = cudaEventQuery((cudaEvent_t) ev_) == cudaSuccess ? 0 : ahead_ms_;
        }
    }

    const Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    if (ahead && !early && !freeze_experts_) route_ms_ = ms_since(t0);
    stats_.route_wait_ms += ms_since(t0);
    const Clock::time_point t_route0 = Clock::now();

    const size_t cb_row = (size_t) n_expert_ + 1;
    const int32_t* d_tok = tab_;
    const int32_t* d_place = d_tok + cap;
    const int32_t* d_bounds = d_place + cap;
    const int32_t* d_rel = d_bounds + n_expert_ + 1;
    const float* d_w = (const float*) (d_rel + 2 * n_expert_ + 2);
    const int32_t* d_cb = (const int32_t*) (d_w + cap);
    const int32_t* d_tb = d_cb + kClasses * cb_row;

    // A token's routing is a softmax over every expert and a search for the largest few.  On one thread it was
    // 0.9 s of the 2.4 s a 7,709-token prompt took with 40 layers of 256 experts, so the host's threads take a
    // stretch of tokens each.
    const CacheBias row_cb{L.slot.data(), opt_.cache_bias};
    const int parts = on_card ? 0 : std::min(workers_->threads(), (n + kStageRows - 1) / kStageRows);
    if (on_card) std::copy(h_ids_, h_ids_ + rr, ids_.begin());
    if (parts > 0) workers_->run(parts, [&](int p) {
        float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
        const int end = (int) ((int64_t) n * (p + 1) / parts);
        for (int t = (int) ((int64_t) n * p / parts); t < end; ++t)
            route(il_at, h_rl_ + (size_t) t * n_expert_, tok_ ? tok_[t] : -1, ids_.data() + (size_t) t * n_used_,
                  w + (size_t) t * n_used_, tmp, layer_bias ? &row_cb : nullptr);
    });
    count_.assign((size_t) n_expert_, 0);
    for (int i = 0; i < rr; ++i) {
        ++count_[(size_t) ids_[(size_t) i]];
        ++use_[(size_t) il * n_expert_ + (size_t) ids_[(size_t) i]];
        // what moe() counts for follow(): the cache keeps trading for the experts the answer uses
        if (answer && n_swap_ > 0) recent_[(size_t) il * n_expert_ + (size_t) ids_[(size_t) i]] += 1.f;
        if (pool_) prompt_use_[(size_t) il * n_expert_ + (size_t) ids_[(size_t) i]] += 1.f;
    }
    int n_tail = 0;
    left_out_.assign((size_t) n_expert_, 0);
    if (answer && opt_.skip_weight > 0.f) {
        for (int t = 0; t < n; ++t) {
            float w_all = 0.f;
            for (int k = 0; k < n_used_; ++k) w_all += w[(size_t) t * n_used_ + k];
            for (int k = 0; k < n_used_; ++k) {
                const float rel_w = w_all > 0.f ? w[(size_t) t * n_used_ + k] / w_all : 1.f;
                if (rel_w >= opt_.skip_weight) left_out_[(size_t) ids_[(size_t) t * n_used_ + k]] = 2;
            }
        }
        for (int e = 0; e < n_expert_; ++e) {
            const bool out = count_[(size_t) e] > 0 && !L.slot[(size_t) e] && left_out_[(size_t) e] != 2;
            left_out_[(size_t) e] = out;
            if (!out) continue;
            stats_.tail_experts += count_[(size_t) e];
            n_tail += count_[(size_t) e];
            count_[(size_t) e] = 0;
        }
    } else if (answer && opt_.tail_skip > 0) {
        for (int i = 0; i < rr; ++i)
            if (i % n_used_ < opt_.tail_skip) left_out_[(size_t) ids_[(size_t) i]] = 2;   // ranked high by a token: kept
        for (int e = 0; e < n_expert_; ++e) {
            const bool out = count_[(size_t) e] > 0 && !L.slot[(size_t) e] && left_out_[(size_t) e] != 2;
            left_out_[(size_t) e] = out;
            if (!out) continue;
            stats_.tail_experts += count_[(size_t) e];
            n_tail += count_[(size_t) e];
            count_[(size_t) e] = 0;
        }
    }
    if (pool_ && il == first_moe_layer()) prompt_rows_ += n;
    // The CPU computes some of the routed experts outside VRAM while the others are copied: the ones the fewest
    // tokens chose, whose copy costs as much as any other's and which cost the CPU about as much as their tokens.
    int n_spare = 0, n_cpu = 0;
    const int size = std::clamp((int) std::bit_width((unsigned) n) - 6, 0, 4);   // which of share_
    on_cpu_.assign((size_t) n_expert_, 0);
    if (spare) {
        spare_.clear();
        for (int e = 0; e < n_expert_; ++e)
            if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] &&
                (!pool_ || is_kept_warm((size_t) il * n_expert_ + (size_t) e) || pool_has(il, e)))
                spare_.push_back(e);
        std::stable_sort(spare_.begin(), spare_.end(),
                         [&](int32_t a, int32_t b) { return count_[(size_t) a] < count_[(size_t) b]; });
        n_spare = (int) spare_.size();
        const double s = opt_.cpu_share > 0 ? std::min(opt_.cpu_share, 1.f) : share_[size];
        n_cpu = (int) std::lround(s * n_spare);
        for (int j = 0; j < n_cpu; ++j) on_cpu_[(size_t) spare_[(size_t) j]] = 1;
    }
    // The cached experts that have rows, class after class and a class's in the order of the slots (chan_ has
    // every cached expert in that order); the experts already on their way; then the others that have rows.
    chan_.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (L.slot[(size_t) e]) chan_.push_back(e);
    std::sort(chan_.begin(), chan_.end(),
              [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
    const int n_chan = (int) chan_.size();
    group_.clear();
    for (int c = 0; c < kClasses; ++c)
        for (const int32_t e : chan_)
            if (count_[(size_t) e] > 0 && tile_class(count_[(size_t) e]) == c) group_.push_back(e);
    const int n_cached = (int) group_.size();
    group_.insert(group_.end(), L.ahead.begin(), L.ahead.begin() + n_ahead);
    sent_.assign((size_t) n_expert_, 0);
    for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
    for (int e = 0; e < n_expert_; ++e)
        if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] && !sent_[(size_t) e] && !on_cpu_[(size_t) e])
            group_.push_back(e);
    const int n_group = (int) group_.size();
    auto rows_of = [&](int g) { return count_[(size_t) group_[(size_t) g]]; };

    const size_t gu2 = L.gu2(), step = L.gu_step;   // a slot's down is gu2 in; staged experts are step apart
    // a round is what the staging buffer holds at a time; round_ has the first group of each, and the end.
    // When multiple staging rounds are needed (e.g. single-call prompts where primo_round_major_layer does not run)
    // and stage_overlap is on, split stage_ into two non-overlapping ping-pong halves so staging round r+1 on up_
    // overlaps with cached() / round r MMQ compute on st_ (100% bit-exact).
    const size_t exp_bytes_m = step + L.d_bytes;
    const int per_round_full = (int) (stage_bytes_ / exp_bytes_m);
    const size_t pp_guard_tail = pad(256 + kTail);
    const size_t pp_half_bytes = stage_bytes_ > pp_guard_tail ? ((stage_bytes_ - pp_guard_tail) / 2) & ~size_t(255) : 0;
    const int per_half = (int) (pp_half_bytes / exp_bytes_m);
    const int n_uncached_grp = n_group - n_cached;
    const bool pp_rows = !L.f32rows && !early && n_ahead == 0 &&
                         (opt_.stage_overlap || (L.no_gate && per_half >= 32)) &&
                         n_uncached_grp > per_round_full && per_half >= 2;
    const int per_round = pp_rows ? per_half : per_round_full;
    uint8_t* const pp_buf[2] = {stage_, pp_rows ? stage_ + pp_half_bytes + pp_guard_tail : stage_};
    round_.assign(1, n_cached);
    if (n_ahead > 0) round_.push_back(n_cached + n_ahead);
    while (round_.back() < n_group) round_.push_back(std::min(round_.back() + per_round, n_group));
    const int n_round = (int) round_.size() - 1;
    // the size classes of a round's experts (an f32rows layer's go one cuBLAS product each: one class)
    const int n_tile = L.f32rows ? 1 : (int) staged_tiles_.size() + 1;
    const size_t tile_row = (size_t) 2 * n_expert_ + 2;
    const auto tile_of = [&](int rows) {
        int t = 0;
        while (t < n_tile - 1 && rows > staged_tiles_[(size_t) t]) ++t;
        return t;
    };
    int at = 0;
    for (int g = 0; g < n_cached; ++g) {
        bounds[g] = at;
        first_[(size_t) group_[(size_t) g]] = at;
        at += rows_of(g);
    }
    bounds[n_cached] = at;
    round_row_.assign((size_t) n_round + 1, 0);
    if (n_tile == 1) {
        for (int g = n_cached; g < n_group; ++g) {
            bounds[g] = at;
            first_[(size_t) group_[(size_t) g]] = at;
            at += rows_of(g);
        }
        bounds[n_group] = at;
        for (int r = 0; r <= n_round; ++r) round_row_[(size_t) r] = bounds[round_[(size_t) r]];
    } else {
        // A round's rows lie class after class, and a class has bounds in which the other classes' experts have none
        // (as the cached experts' cb below), so that a launch's tile is as wide as its class's largest expert needs.
        // A row's product does not depend on the tile it is in, so the results are one launch's (within rounding
        // where MMQ uses stream-k).
        for (int r = 0; r < n_round; ++r) {
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            round_row_[(size_t) r] = at;
            for (int k = 0; k < n_tile; ++k) {
                int32_t* ta = tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                int32_t* tr = ta + (size_t) n_tile * tile_row;
                for (int j = 0; j < m; ++j) {
                    ta[j] = at;
                    tr[j] = at - round_row_[(size_t) r];
                    if (tile_of(rows_of(g0 + j)) == k) {
                        first_[(size_t) group_[(size_t) (g0 + j)]] = at;
                        at += rows_of(g0 + j);
                    }
                }
                ta[m] = at;
                tr[m] = at - round_row_[(size_t) r];
            }
        }
        round_row_[(size_t) n_round] = at;
        bounds[n_group] = at;
    }
    const int rg = at;   // the card's rows
    host_.clear();
    for (int i = 0; i < rr; ++i) {
        const size_t e = (size_t) ids_[(size_t) i];
        if (left_out_[e]) {   // left out (tail_skip): no row, and nothing of it in the sum
            w[i] = 0.f;
            continue;
        }
        if (on_cpu_[e]) {   // by token, as cpu_experts() takes them, and nothing of it in the card's sum
            if (const uint8_t* p = pool_has(il, (int) e))
                host_.push_back({p, L.u_bytes > 0 ? p + L.gu_bytes : nullptr, p + L.gu2(), w[i], i / n_used_});
            else
                host_.push_back({L.exp_gate + e * L.gu_stride, L.u_bytes > 0 ? L.exp_up + e * L.u_stride : nullptr,
                                 L.exp_down + e * L.d_bytes, w[i], i / n_used_});
            if (!L.gu_scale.empty()) host_.back().gu_scale = L.gu_scale[e];
            w[i] = 0.f;
            continue;
        }
        const int row = first_[e]++;
        tok[row] = i / n_used_;
        place[row] = i;
    }
    if (L.f32rows) {   // each place's row, for moe_sum_idx(); the CPU's and the left-out places have none
        std::fill(h_inv_, h_inv_ + rr, -1);
        for (int r = 0; r < rg; ++r) h_inv_[place[r]] = r;
        ck(cudaMemcpyAsync(d_inv_, h_inv_, (size_t) rr * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
           "expert rows");
    }
    for (int r = 0; n_tile == 1 && r < n_round; ++r)
        for (int g = round_[(size_t) r]; g <= round_[(size_t) r + 1]; ++g)
            rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];
    // A class's launch runs over every cached expert of a run of slots, and the others must have no rows in it:
    // cb has, for each class, where an expert's rows start when only that class's experts have any.
    for (int c = 0, at = 0; c < kClasses; ++c) {
        int32_t* b = cb + (size_t) c * cb_row;
        for (int j = 0; j < n_chan; ++j) {
            b[j] = at;
            const int rows = count_[(size_t) chan_[(size_t) j]];
            if (rows > 0 && tile_class(rows) == c) at += rows;
        }
        b[n_chan] = at;
    }
    ck(cudaMemcpyAsync(tab_, h_tab_,
                       (3 * cap + 3 * (size_t) n_expert_ + 3 + kClasses * cb_row + 2 * n_tile * tile_row * (n_tile > 1)) *
                           sizeof(int32_t),
                       cudaMemcpyHostToDevice, cs(st_)),
       "expert rows");
    if (prof_.on) prof_.route += ms_since(t_route0);

    const int rc = bounds[n_cached];   // the rows of the cached experts
    if (answer) {   // an answer's window: counted as decoding, the staged rows as misses
        stats_.gpu_experts += rc;
        stats_.staged_experts += rg - rc;
    } else {
        stats_.batch_cached += rc;
        stats_.batch_staged += rg - rc;
    }

    const float limit = clamp_exp_[(size_t) il];
    const int gt = (int) L.gu_type, ut = (int) L.u_type, dt = (int) L.d_type;
    // the down rows keep their sums in halves (MMQ's; an f32rows layer's are floats)
    const bool guard = half_sum_guard_ && !L.f32rows && Mmq::half_sums(dt);
    const int64_t ff = n_ff_exp_, ff2 = L.no_gate ? ff : 2 * ff;
    // A mixed layer multiplies gate and up apart, n_ff rows each, up's into the second half of a row: its rows
    // quantized for up's type too, since quantize() writes them for the matrix type they meet.
    const int64_t gu_rows = (L.mixed() || L.no_gate) ? ff : ff2;
    const bool share_mqu = L.mixed() && !L.f32rows && Mmq::q8_layout(ut) == Mmq::q8_layout(gt);
    void* const mqu_ptr = share_mqu ? mq_ : mqu_;
    const auto up_mul = [&](const uint8_t* w, size_t stride, int m, const int32_t* bounds, int64_t most) {
        if (L.mixed())
            mmq_->mul(w + L.gu_bytes, ut, ff, ed, stride, m, mqu_ptr, bounds, iota_, rg, most, gu_ + ff, ff2, st_);
    };
    // SITU (Inkling 2) for the rows r0 to r0 + rows of gu_ into hx_ (or directly into MMQ Q8_1 mq_out when non-null).
    const auto situ_at = [&](int g0, int g1, int r0, int rows, void* mq_out = nullptr) -> bool {
        struct Run {
            int start, count;
            float scale;
        };
        std::vector<Run> runs;
        for (int g = g0; g < g1; ++g) {
            const size_t e = (size_t) group_[(size_t) g];
            if (count_[e] > 0) runs.push_back({first_[e] - count_[e] - r0, count_[e], L.gu_scale.empty() ? 1.f : L.gu_scale[e]});
        }
        std::sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.start < b.start; });
        if ((int) runs.size() > ink::kSituGroups) throw std::logic_error("moe_rows: more experts than SITU's groups");
        if (mq_out) {
            Mmq::SituGroups sg{};
            sg.n = (int) runs.size();
            int at = 0;
            for (int k = 0; k < sg.n; ++k) {
                if (runs[(size_t) k].start != at) throw std::logic_error("moe_rows: an expert's rows are not where SITU looks");
                sg.start[k] = at;
                sg.scale[k] = runs[(size_t) k].scale;
                at += runs[(size_t) k].count;
            }
            if (at != rows) throw std::logic_error("moe_rows: SITU's groups do not cover the rows");
            sg.start[sg.n] = rows;
            if (Mmq::quantize_situ(gu_ + (size_t) r0 * ff2, mq_out, dt, ff, rows, sg, situ_.beta, situ_.linear_beta, st_))
                return true;
        }
        ink::SituGroups sg{};
        sg.n = (int) runs.size();
        int at = 0;
        for (int k = 0; k < sg.n; ++k) {
            if (runs[(size_t) k].start != at) throw std::logic_error("moe_rows: an expert's rows are not where SITU looks");
            sg.start[k] = at;
            sg.scale[k] = runs[(size_t) k].scale;
            at += runs[(size_t) k].count;
        }
        if (at != rows) throw std::logic_error("moe_rows: SITU's groups do not cover the rows");
        sg.start[sg.n] = rows;
        ink::situ_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, sg, situ_.beta,
                       situ_.linear_beta, st_);
        return false;
    };
    int holds = -1;   // the round in the buffer when this call is done
    // The card's part.  With the CPU's beside it, or experts left out, the rows of those places are left at nothing.
    const auto card = [&] {
        if (n_cpu > 0 || n_tail > 0)
            ck(cudaMemsetAsync(dx_, 0, (size_t) rr * ed * sizeof(float), cs(st_)), "expert rows");
        // an f32rows layer's rows as floats in expert order, in dx_ (each expert's down product comes back over them)
        if (rg > 0 && L.f32rows) {   // as BF16, as the CPU's product takes them
            gather_rows(xn_, d_tok, dx_, ed, rg, st_);
            if (!bf16_x_) round_bf16(dx_, (size_t) rg * ed, st_);
        } else if (rg > 0) Mmq::quantize(xn_, d_tok, mq_, gt, ed, ed, rg, st_);
        if (rg > 0 && L.mixed() && !L.f32rows && !share_mqu) Mmq::quantize(xn_, d_tok, mqu_, ut, ed, ed, rg, st_);

        // The cached experts whose slots lie one behind the other are the matrices of one launch, as the experts of
        // a staging round are; a launch for each class that has rows among them.
    const bool prof = prof_.on;
    double tp = 0;
    if (prof) tp = prof_sync(st_);
    if (L.f32rows) {
        if (rc > 0) {
            if (bf16_x_) f32_to_bf16(dx_, bf16_x_, (size_t) rc * n_embd_, st_);
                for (int g = 0; g < n_cached; ++g) {
                    const int rows_g = rows_of(g), at_g = bounds[g];
                    if (rows_g == 0) continue;
                    const uint16_t* sl = (const uint16_t*) L.slot[(size_t) group_[(size_t) g]];
                    if (bf16_x_) {
                        gemm_bf16(blas_, sl, bf16_x_ + (size_t) at_g * n_embd_, gu_ + (size_t) at_g * ff2, n_embd_,
                                  (int) gu_rows, (int) gu_rows, rows_g);
                    } else {
                        bf16_to_f32(sl, wf_, (size_t) gu_rows * n_embd_, st_);
                        gemm_f32(blas_, wf_, dx_ + (size_t) at_g * n_embd_, gu_ + (size_t) at_g * ff2, n_embd_,
                                 (int) gu_rows, (int) gu_rows, rows_g);
                    }
                }
                if (situ_on_) situ_at(0, n_cached, 0, rc);
                else if (gelu_) geglu_rows(gu_, hx_, n_ff_exp_, rc, st_);
                else swiglu_clamp_rows(gu_, hx_, n_ff_exp_, rc, limit, st_);
                if (bf16_x_) f32_to_bf16(hx_, bf16_x_, (size_t) rc * ff, st_);
                else round_bf16(hx_, (size_t) rc * ff, st_);
                for (int g = 0; g < n_cached; ++g) {
                    const int rows_g = rows_of(g), at_g = bounds[g];
                    if (rows_g == 0) continue;
                    const uint16_t* sl = (const uint16_t*) (L.slot[(size_t) group_[(size_t) g]] + gu2);
                    if (bf16_x_) {
                        gemm_bf16(blas_, sl, bf16_x_ + (size_t) at_g * ff, dx_ + (size_t) at_g * n_embd_, (int) ff,
                                  n_embd_, n_embd_, rows_g);
                    } else {
                        bf16_to_f32(sl, wf_, (size_t) n_embd_ * ff, st_);
                        gemm_f32(blas_, wf_, hx_ + (size_t) at_g * ff, dx_ + (size_t) at_g * n_embd_, (int) ff,
                                 n_embd_, n_embd_, rows_g);
                    }
                }
            }
        } else {
            auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
            runs_.clear();
            for (int j = 0; j < n_chan;) {
                int m = 1, most[kClasses] = {}, first_c[kClasses], last_c[kClasses];
                for (int c = 0; c < kClasses; ++c) { first_c[c] = j + n_chan; last_c[c] = -1; }
                while (j + m < n_chan && slot_of(j + m) == slot_of(j + m - 1) + L.slot_bytes) ++m;
                for (int i = j; i < j + m; ++i) {
                    const int rows = count_[(size_t) chan_[(size_t) i]];
                    if (rows > 0) {
                        const int c = tile_class(rows);
                        most[c] = std::max(most[c], rows);
                        first_c[c] = std::min(first_c[c], i);
                        last_c[c] = std::max(last_c[c], i);
                    }
                }
                for (int c = 0; c < kClasses; ++c) {
                    if (most[c] <= 0) continue;
                    runs_.push_back({c, first_c[c], last_c[c] - first_c[c] + 1, most[c]});
                }
                j += m;
            }
            int n_run[kClasses] = {}, c0[kClasses + 1] = {};   // a class's runs; where its experts start in group_
            for (const Run& r : runs_) ++n_run[r.c];
            for (int c = 0, g = 0; c < kClasses; ++c) {
                c0[c] = g;
                while (g < n_cached && tile_class(rows_of(g)) == c) ++g;
            }
            c0[kClasses] = n_cached;
            bool by_tab[kClasses];
            for (int c = 0; c < kClasses; ++c)
                by_tab[c] = L.tab && c0[c + 1] > c0[c] && (c0[c + 1] - c0[c] + Mmq::kTab - 1) / Mmq::kTab < n_run[c];
            const auto cached = [&](bool down) {
                for (const Run& r : runs_) {
                    if (by_tab[r.c]) continue;
                    const int32_t* b = d_cb + (size_t) r.c * cb_row + r.j;
                    if (down)
                        mmq_->mul(slot_of(r.j) + gu2, dt, ed, ff, L.slot_bytes, r.m, mq2_, b, d_place, rc, r.most,
                                  dx_, ed, st_);
                    else {
                        mmq_->mul(slot_of(r.j), gt, gu_rows, ed, L.slot_bytes, r.m, mq_, b, iota_, rg, r.most, gu_,
                                  ff2, st_);
                        up_mul(slot_of(r.j), L.slot_bytes, r.m, b, r.most);
                    }
                }
                for (int c = 0; c < kClasses; ++c) {
                    if (!by_tab[c]) continue;
                    for (int g0 = c0[c]; g0 < c0[c + 1]; g0 += Mmq::kTab) {
                        const int m = std::min(Mmq::kTab, c0[c + 1] - g0);
                        const void* tab[Mmq::kTab];
                        int most = 0;
                        for (int k = 0; k < m; ++k) {
                            tab[k] = L.slot[(size_t) group_[(size_t) (g0 + k)]] + (down ? gu2 : 0);
                            most = std::max(most, rows_of(g0 + k));
                        }
                        const bool launched =
                            down ? mmq_->mul_tab(tab, dt, ed, ff, m, mq2_, d_bounds + g0, d_place, rc, most, dx_,
                                                 ed, st_)
                                 : mmq_->mul_tab(tab, gt, ff2, ed, m, mq_, d_bounds + g0, iota_, rg, most, gu_,
                                                 ff2, st_);
                        if (!launched) throw std::runtime_error("mmq: no pointer-table launch for the cached experts");
                    }
                }
            };
            cached(false);
            if (rc > 0) {
                bool fused = false;
                if (!guard) {
                    if (L.no_gate) fused = Mmq::quantize_relu_sqr(gu_, mq2_, dt, ff, rc, relu_sqr_clamp_, st_);
                    else if (situ_on_) fused = situ_at(0, n_cached, 0, rc, mq2_);
                    else if (gelu_) fused = Mmq::quantize_geglu(gu_, mq2_, dt, ff, rc, st_);
                    else fused = Mmq::quantize_swiglu(gu_, mq2_, dt, ff, rc, limit, st_);
                }
                if (!fused) {
                    if (L.no_gate) relu_sqr_clamp(gu_, hx_, (int64_t) rc * n_ff_exp_, relu_sqr_clamp_, st_);
                    else if (situ_on_) situ_at(0, n_cached, 0, rc);
                    else if (gelu_) geglu_rows(gu_, hx_, n_ff_exp_, rc, st_);
                    else swiglu_clamp_rows(gu_, hx_, n_ff_exp_, rc, limit, st_);
                    if (guard) guard_half_sums(hx_, ff, n_ff_exp_, rc, hf_, st_);
                    Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
                }
            }
            cached(true);
            if (guard && rc > 0) scale_rows(dx_, ed, ed, rc, d_place, hf_, false, st_);
        }
        // Launch round 0 staging on up_ AFTER queuing cached() GPU kernels onto st_ so CPU disk I/O overlaps
        // 100% with cached() execution on the GPU!
        if (pp_rows && n_round > 0) {
            if ((answer || n_cpu > 0) && !stagers_) stagers_ = std::make_unique<Workers>(4);
            ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
            stage_to(pp_buf[0], L, group_.data() + round_[0], round_[1] - round_[0], up_, n_cpu > 0 || answer);
            ck(cudaEventRecord((cudaEvent_t) ev_pp_up_[0], cs(up_)), "expert staging");
        }
        if (prof) { const double t1 = prof_sync(st_); prof_.moe_cached += t1 - tp; tp = t1; }

        // The round the buffer holds goes first and is not copied.  If it holds none of this call's, the experts
        // that go ahead are copied last, so the next call finds them.  The order does not change a round's launches.
        int kept = -1;
        for (int r = 0; !pp_rows && r < n_round && mine && kept < 0; ++r) {
            const auto first = group_.begin() + round_[(size_t) r], last = group_.begin() + round_[(size_t) r + 1];
            if ((size_t) (last - first) == staged_.size() && std::equal(first, last, staged_.begin())) kept = r;
        }
        const int from = !pp_rows && mine && kept < 0 ? 1 : 0;
        holds = early ? 0 : kept;
        for (int turn = 0; turn < n_round; ++turn) {
            const int r = pp_rows ? turn
                        : kept < 0 ? (turn + from) % n_round : turn == 0 ? kept : turn - (turn <= kept ? 1 : 0);
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            const size_t down_at = pad((size_t) m * step);
            const int r0 = round_row_[(size_t) r], rows = round_row_[(size_t) r + 1] - r0;
            uint8_t* const cur_stage = pp_rows ? pp_buf[turn & 1] : stage_;
            if (pp_rows) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_pp_up_[turn & 1], 0), "expert staging");
            } else if (r == kept) {
                // the buffer has it
            } else if (r == 0 && early) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
            } else if (rows > 0) {
                // an answer's window: the four stagers copy, so the expert workers sleep instead of spinning
                if (answer && !stagers_) stagers_ = std::make_unique<Workers>(4);
                if (n_round == 1 && overlap_on) {
                    // One round: its copy goes on the upload stream, under the cached experts' kernels queued
                    // above, and the compute stream takes it up when it lands.  More rounds reuse the buffer, so
                    // a round's copy has to follow the round before it on the compute stream.
                    ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
                    stage(L, group_.data() + g0, m, up_, n_cpu > 0 || answer);
                    ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
                    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
                } else {
                    stage(L, group_.data() + g0, m, st_, n_cpu > 0 || answer);
                }
                holds = r;
            }
            if (prof) { const double t1 = prof_sync(st_); prof_.moe_stage += t1 - tp; tp = t1; }
            if (rows == 0) {
                if (pp_rows) {
                    const int s = turn & 1;
                    ck(cudaEventRecord((cudaEvent_t) ev_pp_st_[s], cs(st_)), "expert staging");
                    if (turn + 1 < n_round) {
                        const int ns = (turn + 1) & 1;
                        if (turn + 1 >= 2)
                            ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_pp_st_[ns], 0), "expert staging");
                        stage_to(pp_buf[ns], L, group_.data() + round_[(size_t) turn + 1],
                                 round_[(size_t) turn + 2] - round_[(size_t) turn + 1], up_, n_cpu > 0 || answer);
                        ck(cudaEventRecord((cudaEvent_t) ev_pp_up_[ns], cs(up_)), "expert staging");
                    }
                }
                continue;   // nothing routed to the experts that go ahead
            }
            int most = 0;
            for (int g = g0; g < g0 + m; ++g) most = std::max(most, rows_of(g));
            // with size classes, a launch for each class that has rows in the round, as wide a tile as its experts need
            const auto each_class = [&](auto&& launch) {
                if (n_tile == 1) return launch(0, most);
                for (int k = 0; k < n_tile; ++k) {
                    int top = 0;
                    for (int g = g0; g < g0 + m; ++g)
                        if (tile_of(rows_of(g)) == k) top = std::max(top, rows_of(g));
                    if (top > 0) launch(k, top);
                }
            };
            if (L.f32rows) {   // each staged expert: native BF16 TC GEMM on sm_80+, else widen into wf_ + gemm_f32
                if (bf16_x_) f32_to_bf16(dx_ + (size_t) r0 * n_embd_, bf16_x_, (size_t) rows * n_embd_, st_);
                for (int j = 0; j < m; ++j) {
                    const int rows_j = rows_of(g0 + j), at_j = bounds[g0 + j];
                    if (rows_j == 0) continue;
                    const uint16_t* w_gu = (const uint16_t*) (cur_stage + (size_t) j * step);
                    if (bf16_x_) {
                        gemm_bf16(blas_, w_gu, bf16_x_ + (size_t) (at_j - r0) * n_embd_, gu_ + (size_t) at_j * ff2,
                                  n_embd_, (int) gu_rows, (int) gu_rows, rows_j);
                    } else {
                        bf16_to_f32(w_gu, wf_, (size_t) gu_rows * n_embd_, st_);
                        gemm_f32(blas_, wf_, dx_ + (size_t) at_j * n_embd_, gu_ + (size_t) at_j * ff2, n_embd_,
                                 (int) gu_rows, (int) gu_rows, rows_j);
                    }
                }
            } else {
                each_class([&](int k, int top) {
                    const int32_t* b = n_tile == 1 ? d_bounds + g0 : d_tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                    mmq_->mul(cur_stage, gt, gu_rows, ed, step, m, mq_, b, iota_, rg, top, gu_, ff2, st_);
                    up_mul(cur_stage, step, m, b, top);
                });
            }
            bool fused = false;
            if (!L.f32rows && !guard) {
                if (L.no_gate) fused = Mmq::quantize_relu_sqr(gu_ + (size_t) r0 * ff2, mq2_, dt, ff, rows, relu_sqr_clamp_, st_);
                else if (situ_on_) fused = situ_at(g0, g0 + m, r0, rows, mq2_);
                else if (gelu_) fused = Mmq::quantize_geglu(gu_ + (size_t) r0 * ff2, mq2_, dt, ff, rows, st_);
                else fused = Mmq::quantize_swiglu(gu_ + (size_t) r0 * ff2, mq2_, dt, ff, rows, limit, st_);
            }
            if (!fused) {
                if (L.no_gate) relu_sqr_clamp(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, (int64_t) rows * n_ff_exp_, relu_sqr_clamp_, st_);
                else if (situ_on_) situ_at(g0, g0 + m, r0, rows);
                else if (gelu_) geglu_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, st_);
                else swiglu_clamp_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, limit, st_);
                if (guard) guard_half_sums(hx_ + (size_t) r0 * ff, ff, n_ff_exp_, rows, hf_ + r0, st_);
            }
            if (L.f32rows) {   // each staged expert: its down product over its gathered rows
                if (bf16_x_) f32_to_bf16(hx_ + (size_t) r0 * ff, bf16_x_, (size_t) rows * ff, st_);
                else round_bf16(hx_ + (size_t) r0 * ff, (size_t) rows * ff, st_);
                for (int j = 0; j < m; ++j) {
                    const int rows_j = rows_of(g0 + j), at_j = bounds[g0 + j];
                    if (rows_j == 0) continue;
                    const uint16_t* w_dn = (const uint16_t*) (cur_stage + down_at + (size_t) j * L.d_bytes);
                    if (bf16_x_) {
                        gemm_bf16(blas_, w_dn, bf16_x_ + (size_t) (at_j - r0) * ff, dx_ + (size_t) at_j * n_embd_,
                                  (int) ff, n_embd_, n_embd_, rows_j);
                    } else {
                        bf16_to_f32(w_dn, wf_, (size_t) n_embd_ * ff, st_);
                        gemm_f32(blas_, wf_, hx_ + (size_t) at_j * ff, dx_ + (size_t) at_j * n_embd_, (int) ff,
                                 n_embd_, n_embd_, rows_j);
                    }
                }
                if (prof) { const double t1 = prof_sync(st_); prof_.moe_staged += t1 - tp; tp = t1; }
                continue;
            }
            if (!fused) Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);
            each_class([&](int k, int top) {
                const int32_t* b = (n_tile == 1 ? d_rel + (g0 - n_cached + r)
                                                : d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));
                mmq_->mul(cur_stage + down_at, dt, ed, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, ed,
                          st_);
            });
            if (guard) scale_rows(dx_, ed, ed, rows, d_place + r0, hf_ + r0, false, st_);
            if (pp_rows) {
                const int s = turn & 1;
                ck(cudaEventRecord((cudaEvent_t) ev_pp_st_[s], cs(st_)), "expert staging");
                if (turn + 1 < n_round) {
                    const int ns = (turn + 1) & 1;
                    if (turn + 1 >= 2)
                        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_pp_st_[ns], 0), "expert staging");
                    stage_to(pp_buf[ns], L, group_.data() + round_[(size_t) turn + 1],
                             round_[(size_t) turn + 2] - round_[(size_t) turn + 1], up_, n_cpu > 0 || answer);
                    ck(cudaEventRecord((cudaEvent_t) ev_pp_up_[ns], cs(up_)), "expert staging");
                }
            }
            if (prof) { const double t1 = prof_sync(st_); prof_.moe_staged += t1 - tp; tp = t1; }
        }
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
    };
    const double t_rt_end = prof_.on ? std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count() : 0;
    (void) t_rt_end;
    if (n_cpu == 0) {
        card();
    } else {   // the card's part on a thread of its own, and the CPU's on the workers
        if (!stagers_) stagers_ = std::make_unique<Workers>(4);   // one thread copied slower than the bus
        Clock::time_point done;
        Behind behind;
        const Clock::time_point start = Clock::now();
        behind.go([&] {
            cudaSetDevice(device_);   // a thread starts on card 0
            card();
            ck(cudaStreamSynchronize(cs(st_)), "expert staging");
            done = Clock::now();
        });
        cpu_experts(*workers_, host_.data(), (int) host_.size(), n, gt, ut, dt, ed, n_ff_exp_, h_x_, limit, gelu_,
                    h_cpu_, nullptr, nullptr, nullptr, situ_on_ ? &situ_ : nullptr, L.no_gate, relu_sqr_clamp_);
        const double cpu = ms_since(start);
        behind.wait();
        const double gpu = std::chrono::duration<double, std::milli>(done - start).count();
        stats_.cpu_ms += cpu;
        stats_.cpu_experts += (int64_t) host_.size();
        // the share that would have had both done at once, if each one's time grows with its share
        if (opt_.cpu_share < 0 && n_cpu < n_spare && !freeze_experts_) {
            const double s = (double) n_cpu / n_spare, c = cpu / s, g = gpu / (1 - s);
            share_[size] = std::clamp(0.5 * share_[size] + 0.5 * g / (c + g), 0.05, 0.95);
        }
    }
    const double t_sum0 = prof_.on ? prof_sync(st_) : 0;
    if (L.f32rows) moe_sum_idx(dx_, d_inv_, d_w, fo_, ed, n_used_, n, st_);
    else moe_sum(dx_, d_w, fo_, ed, n_used_, n, st_);
    if (n_cpu > 0) moe_add(n);
    if (prof_.on) prof_.moe_sum += prof_sync(st_) - t_sum0;
    if (ahead && holds >= 0 && !pp_rows) {
        staged_.assign(group_.begin() + round_[(size_t) holds], group_.begin() + round_[(size_t) holds + 1]);
        staged_il_ = il;
    } else if (pp_rows) {
        staged_il_ = -1;
    }
}

// The rows a recorded attention launch is sized for, for n tokens from pos(): the power of two from 1024 that
// holds their rows and the ones before them, or the context if that is less.  room_key() numbers the sizes.
int Engine::room(int n) const { return (int) std::min<int64_t>(int64_t(1024) << room_key(n), opt_.max_context); }

int Engine::room_key(int n) const {
    int key = 0;
    for (int64_t r = 1024; r < pos_ + n; r *= 2) ++key;
    return key;
}

// Records what `work` hands to the stream, as a graph that is launched with one call from then on.
template <class F>
void* Engine::record(F&& work) {
    cudaGraph_t g = nullptr;
    ck(cudaStreamBeginCapture(cs(st_), cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
    recording_ = recorded_ = true;
    try {
        work();
    } catch (...) {
        recording_ = false;
        if (cudaStreamEndCapture(cs(st_), &g) == cudaSuccess && g) cudaGraphDestroy(g);
        cudaGetLastError();   // a capture the failure broke does not end cleanly: the work's exception says why
        throw;
    }
    recording_ = false;
    ck(cudaStreamEndCapture(cs(st_), &g), "cudaStreamEndCapture");
    cudaGraphExec_t exec = nullptr;
    const cudaError_t made = cudaGraphInstantiateWithFlags(&exec, g, 0);
    cudaGraphDestroy(g);
    ck(made, "cudaGraphInstantiate");
    graphs_.push_back(exec);
    return exec;
}

void* Engine::record_fn(const std::function<void()>& work) { return record(work); }

// n tokens from pos() through every layer.  The sequence is not longer for it: the caller says by how much.
void Engine::run(const int32_t* tokens, int n) {
    if (n < 1 || n > rows_) throw std::logic_error("eval takes 1 to max_rows() tokens");
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
    cover(pos_ + n);

    // h_r_ and h_cpu_ may still be the source of the previous call's copies
    ck(cudaStreamSynchronize(cs(st_)), "eval");
    // Greedy answers have to be a function of the request alone: which experts take the GPU path and which the
    // CPU one decides a layer's sums to the last bit (the two paths add in different orders), so the cache's
    // state at the first layer may not depend on whether an upload happened to have finished.  Every expert on
    // its way arrives here, and the followers' arrivals are claimed, before the first token reads the cache.
    // The cost is the upload a window still waits for, a millisecond or so of a token: under 5% of one.
    // STRATA_FREEZE_EXPERTS holds the split still for the whole request instead: the request's first token
    // claims the arrivals and asks for the trades, and the tokens after it see the cache as it was then.
    // follow() above takes the arrivals it finds, so the freeze only has to keep the later ones from asking.
    if (n_swap_ > 0) {
        settle_swaps();
        follow(n < kStageRows ? n : 0);
    }
    tok_ = tokens;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) {   // a later card: the card before it left the rows
        std::memcpy(h_r_, pass_ + (size_t) (pos_ - pass_at_) * r_row, (size_t) n * r_row * sizeof(float));
    } else {
        for (int t = 0; t < n; ++t) {
            float* r = h_r_ + (size_t) t * r_row;
            if (!input(tokens[t], pos_ + t, r) && scale != 1.f)
                for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
    }
    bool replay = opt_.graphs && n <= opt_.window && (windowed_ || block_pass_ || n == 1) && !opt_.dump;
    for (int t = 0; t < n && replay; ++t) replay = !image_at(pos_ + t);
    if (replay) {   // a pair a token: a window's tokens may go one by one, each from its own
        for (int t = 0; t < n; ++t) {
            h_at_[2 * t] = pos_ + t;
            h_at_[2 * t + 1] = turn(pos_ + t);
        }
    }
    if (n < kStageRows) {
        if (replay) copy2(h_r_, r_, n * (int) r_row, h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), st_);
        else copy2(h_r_, r_, n * (int) r_row, nullptr, nullptr, 0, st_);
    } else {
        ck(cudaMemcpyAsync(r_, h_r_, (size_t) n * r_row * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
        if (replay) copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);
    }
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    // A layer's launches around its routed experts.  up(): to its router's copy, with the shared expert behind it.
    // tail(): what the layer does with the experts' sum.  `rec` numbers the recording of m tokens' launches: a
    // call's tokens together are [0, window) by their number, and a half of a window comes after those, by the
    // window's tokens and which half it is.  Which tokens leave their state is the window's, so its halves' too.
    const size_t wn = (size_t) opt_.window, recs = 3 * wn + (size_t) opt_.batch + 1;   // step()'s rows after
    const auto up = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        const bool early = L.moe && !batched(L, m) && early_route_head(il, m);
        const size_t head = ((size_t) head_key(il, m) * 2 + (early ? 1u : 0u)) * recs + rec;
        if (early) {
            if (replay && L.fixed) replayed(L.pre_route, rec, [&] { layer_pre_route(L, il, m); });
            else layer_pre_route(L, il, m);
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        }
        pre_routed_ = early;
        try {
            if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, m); });
            else layer_head(L, il, m);
        } catch (...) {
            pre_routed_ = false;
            throw;
        }
        pre_routed_ = false;
        if (!L.moe || batched(L, m)) return;
        if (!early) ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        if (replay) replayed(L.shared, rec, [&] { moe_shared(L, il, m); });
        else moe_shared(L, il, m);
    };
    const auto tail = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        dbg("ffn", il, fo_, moe_dim());
        if (replay && L.fixed) replayed(L.tail, rec, [&] { layer_tail(L, il, m); });
        else layer_tail(L, il, m);
    };

    // A window's tokens, with experts on the CPU, go through the layers together or in two halves, one behind
    // the other (halves_, which window() sets).  Together, the card's part of a layer and the CPU's take turns:
    // the card waits out the CPU's experts and the CPU the card's layer.  In halves each has work while the
    // other is busy: this thread does nothing but route a half and compute its experts, half after half, and
    // while it does, one of the experts' threads hands the card the other half: its experts' sum, the rest of
    // its layer and the next layer up to the router.  That half's scores are there when its turn comes again.
    //
    // The card's part of a layer takes about as long for two tokens as for one: it reads the layer's dense
    // weights once for all of them, and its launches are the same.  So a window is two halves and not a part a
    // token, which had the card read every layer once for each token.  Halves have the card read it twice where
    // the tokens together have it read once, and that is what the choice between the two turns on.
    //
    // A half's launches are the ones its tokens have in a call of their own, at their rows of the buffers
    // (shift_rows()), so each token comes out as it would alone.
    // With --stage-rows under kStageRows a window's experts take the batch path (moe_rows(), below), whose call
    // does the shared expert and the routing itself: up() leaves them out, and moe() would then miss them, so
    // the halves (which call moe() directly) are not for such a window.
    const bool streamed = mmq_ && n >= opt_.stage_rows && opt_.stage_rows < kStageRows;
    if (n > 1 && windowed_ && !mostly_card_ready() && halves_ && !streamed) {
        const int first[3] = {0, (n + 1) / 2, n};   // half k is the tokens [first[k], first[k + 1])
        const unsigned bits = snap_bits_;           // the window's tokens that leave the recurrent state
        int at = 0;
        // The buffers at half k's rows, and its share of the window's states.  Returns the half's tokens.
        const auto half = [&](int k) {
            shift_rows(first[k] - at);
            at = first[k];
            const int m = first[k + 1] - at;
            snap_bits_ = bits >> at & ((1u << m) - 1u);
            snap_at_ = snap_ + size_t(std::popcount(bits & ((1u << at) - 1u))) * rec_n_;
            ev_ = ev_row_[k];
            return m;
        };
        // Half k on from layer il, whose experts it has (-1: from its start), to the next router's copy.
        const auto go_on = [&](int k, int il, bool add) {
            const int m = half(k);
            const size_t rec = wn + 2 * (size_t) (n - 1) + (size_t) k;
            if (il >= 0) {
                if (add) moe_add(m);
                tail(il, m, rec);
            }
            for (int j = il < 0 ? lo_ : il + 1; j < hi_; ++j) {
                up(j, m, rec);
                if (layers_[(size_t) j].moe) break;
            }
        };
        const auto back = [&] {
            shift_rows(-at);
            at = 0;
            ev_ = ev_row_[0];
            snap_bits_ = bits;
            snap_at_ = snap_;
        };
        struct {
            int k = -1, il = -1;
            bool add = false;
        } late;   // the half whose experts are computed and that has not gone on
        std::exception_ptr failed;
        try {
            for (int k = 0; k < 2; ++k) go_on(k, -1, false);
            for (int il = lo_; il < hi_; ++il) {
                Layer& L = layers_[(size_t) il];
                if (!L.moe) continue;
                for (int k = 0; k < 2; ++k) {
                    // by another thread while this one computes: it must leave the rows as it found them
                    const std::function<void()> other = [&] {
                        try {
                            if (split_) cudaSetDevice(device_);
                            go_on(late.k, late.il, late.add);
                            half(k);
                        } catch (...) {
                            failed = std::current_exception();
                        }
                    };
                    const int m = half(k);
                    const bool add = moe(L, il, m, late.k >= 0 ? &other : nullptr);
                    if (failed) std::rethrow_exception(failed);
                    late = {k, il, add};
                }
            }
            if (late.k >= 0) go_on(late.k, late.il, late.add);
        } catch (...) {
            back();
            throw;
        }
        back();
        return;
    }
    // The routed experts on the card alone for every layer whose experts are all in VRAM (both full-VRAM and
    // whole-layer-packed partial-VRAM tiers): recorded too, once a layer has shown it routes there (Layer::card).
    const bool card = n < kStageRows && card_moe(n);
    const auto on_card = [&](int il, int m, size_t rec) {
        Layer& L = layers_[(size_t) il];
        if (!card || !layer_card_ready(il)) return false;
        if (replay && L.card == 1) replayed(L.card_moe, rec, [&] { moe_card(L, il, m); });
        else if (!moe_card(L, il, m)) return false;
        stats_.gpu_experts += m * n_used_;
        return true;
    };
    // Once every layer has shown that, a call's layers are one recording: on an RTX 5090 the card waited 2 to 4
    // microseconds from one layer's recording to the next, four of them a layer.
    bool whole = card && card_ready() && replay;
    for (int il = lo_; il < hi_ && whole; ++il) {
        const Layer& L = layers_[(size_t) il];
        whole = L.fixed && (!L.moe || (layer_card_ready(il) && L.card == 1));
    }
    // A block of guesses is recorded whole or not at all: a layer's own recordings are a window's, of other kernels.
    if (block_pass_ && !whole) replay = false;
    if (whole) {
        std::vector<int> key{block_pass_ ? -n : n};
        for (int il = lo_; il < hi_; ++il) key.push_back(head_key(il, n));
        void*& pass = passes_[key];
        if (!pass)
            pass = record([&] {
                for (int il = lo_; il < hi_; ++il) {
                    Layer& L = layers_[(size_t) il];
                    layer_head(L, il, n);
                    if (!L.moe) continue;
                    moe_shared(L, il, n);
                    moe_card(L, il, n);
                    layer_tail(L, il, n);
                }
            });
        ck(cudaGraphLaunch((cudaGraphExec_t) pass, cs(st_)), "layer graph");
        for (int il = lo_; il < hi_; ++il) stats_.gpu_experts += layers_[(size_t) il].moe ? n * n_used_ : 0;
        return;
    }
    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        up(il, n, (size_t) n - 1);
        if (!L.moe) continue;
        if (batched(L, n)) moe_rows(L, il, n);
        else if (!on_card(il, n, (size_t) n - 1) && moe(L, il, n)) moe_add(n);
        tail(il, n, (size_t) n - 1);
    }
}

// A row a sequence.  A layer's head is the sequence's own: its row of the buffers (shift_rows()) with the sequence
// bound, recorded and replayed by sequence and row (the sequence's Layer::heads).  The router's copy, the experts
// and the layer's tail take the rows together, as a call of n tokens does: an expert two sequences route to is
// read once for both.  The draft block is not run: a sequence that guesses again later finds its block's rows of
// these tokens missing, which makes its guesses worse and its tokens no different.  On several cards each takes the
// rows from the one before it, a row a sequence in the same order (pass_ from its start), and the last one gives the
// logits.
void Engine::step(const int* seqs, const int32_t* tokens, int n) {
    if (n < 1 || n > std::min(rows_, sequences())) throw std::logic_error("step takes 1 to sequences() tokens");
    MapPause map_pause(*this);
    OnCard here(device_, split_);
    end_read();
    const int home = bound_;
    const auto use = [&](int s) { hold(s); };
    std::vector<int64_t> at((size_t) n);
    for (int i = 0; i < n; ++i) {
        if (seqs[i] < 0 || seqs[i] >= sequences() || std::count(seqs, seqs + i, seqs[i]))
            throw std::logic_error("step: no such sequence, or one twice");
        use(seqs[i]);
        if (pos_ + 1 > opt_.max_context)
            throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");
        cover(pos_ + 1);
        at[(size_t) i] = pos_;
    }

    ck(cudaStreamSynchronize(cs(st_)), "step");
    if (n_swap_ > 0) follow(n);
    tok_ = tokens;
    windowed_ = false;
    snap_bits_ = 0;
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row;
    const float scale = embed_scale();
    if (pass_) std::memcpy(h_r_, pass_, (size_t) n * r_row * sizeof(float));   // a later card
    for (int i = 0; i < n; ++i) {
        use(seqs[i]);
        float* r = h_r_ + (size_t) i * r_row;
        if (!pass_) {
            if (!input(tokens[i], at[(size_t) i], r) && scale != 1.f)
                for (size_t k = 0; k < e_row; ++k) r[k] *= scale;
            for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
        }
        h_at_[2 * i] = at[(size_t) i];
        h_at_[2 * i + 1] = turn(at[(size_t) i]);
    }
    copy2(h_r_, r_, n * (int) r_row, nullptr, nullptr, 0, st_);
    copy2(h_at_, at_, n * 2 * (int) (sizeof(long long) / 4), nullptr, nullptr, 0, st_);

    const size_t wn = (size_t) opt_.window, recs = 3 * wn + (size_t) opt_.batch + 1, rec = (size_t) n - 1;
    const bool replay = opt_.graphs && !opt_.dump;
    const auto replayed = [&](std::vector<void*>& made, size_t key, auto&& work) {
        if (made.size() <= key) made.resize(key + 1, nullptr);
        if (!made[key]) made[key] = record(work);
        ck(cudaGraphLaunch((cudaGraphExec_t) made[key], cs(st_)), "layer graph");
    };
    const bool card = n < kStageRows && card_moe(n);
    // an architecture that takes the rows in one head: their sequences and positions while it does
    std::vector<Row> rows;
    if (batch_heads())
        for (int i = 0; i < n; ++i) rows.push_back({seqs[i], at[(size_t) i]});
    struct Clear {
        const Row*& p;
        ~Clear() { p = nullptr; }
    } clear{rows_of_};
    std::vector<int> key;
    for (int il = lo_; il < hi_; ++il) {
        Layer& L = layers_[(size_t) il];
        if (batch_heads()) {
            const int64_t keep = pos_;
            key.assign(1, n);
            for (int i = 0; i < n; ++i) {
                pos_ = at[(size_t) i];
                key.push_back(seqs[i]);
                key.push_back(head_key(il, 1));
            }
            pos_ = keep;
            rows_of_ = rows.data();
            n_rows_of_ = n;
            if (replay && L.fixed) {
                void*& made = L.rows_heads[key];
                if (!made) made = record([&] { layer_head(L, il, n); });
                ck(cudaGraphLaunch((cudaGraphExec_t) made, cs(st_)), "layer graph");
            } else {
                layer_head(L, il, n);
            }
            rows_of_ = nullptr;
        } else {
            for (int i = 0; i < n; ++i) {
                use(seqs[i]);
                shift_rows(i);
                pos_ = at[(size_t) i];
                const size_t head = ((size_t) head_key(il, 1) * 2) * recs + 3 * wn + (size_t) i;
                if (replay && L.fixed) replayed(L.heads, head, [&] { layer_head(L, il, 1); });
                else layer_head(L, il, 1);
                shift_rows(-i);
                pos_ = at[(size_t) i];
            }
        }
        if (!L.moe) continue;
        if (batched(L, n)) {
            moe_rows(L, il, n);
        } else {
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            if (replay) replayed(L.shared, rec, [&] { moe_shared(L, il, n); });
            else moe_shared(L, il, n);
            if (card && layer_card_ready(il) && L.card == 1 && replay) {
                replayed(L.card_moe, rec, [&] { moe_card(L, il, n); });
                stats_.gpu_experts += n * n_used_;
            } else if (card && layer_card_ready(il) && moe_card(L, il, n)) {
                stats_.gpu_experts += n * n_used_;
            } else if (moe(L, il, n)) {
                moe_add(n);
            }
        }
        if (!batch_tails()) {
            for (int i = 0; i < n; ++i) {
                use(seqs[i]);
                shift_rows(i);
                pos_ = at[(size_t) i];
                const size_t tkey = 3 * wn + (size_t) i;
                if (replay && L.fixed) replayed(L.tail, tkey, [&] { layer_tail(L, il, 1); });
                else layer_tail(L, il, 1);
                shift_rows(-i);
                pos_ = at[(size_t) i];
            }
        } else {
            if (replay && L.fixed) replayed(L.tail, rec, [&] { layer_tail(L, il, n); });
            else layer_tail(L, il, n);
        }
    }

    if (next_) {
        float* h = pass_rows(n);
        ck(cudaMemcpyAsync(h, r_, (size_t) n * r_row * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "the next card");
        ck(cudaStreamSynchronize(cs(st_)), "the next card");
        next_->pass_ = h;
        next_->step(seqs, tokens, n);
    } else {
        output_rows(0, n, xn_);
        lin(output_, xn_, wlogits_, n);
        finish_logits(wlogits_, n);
        ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) n * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                           cs(st_)),
           "logits");
        ck(cudaStreamSynchronize(cs(st_)), "step");
    }
    for (int i = 0; i < n; ++i) {
        use(seqs[i]);
        pos_ = at[(size_t) i] + 1;
        ahead_pos_ = -1;
    }
    use(home);
    stats_.tokens += n;
}

void Engine::shift_rows(ptrdiff_t by) {
    const ptrdiff_t e = n_embd_, ed = moe_dim();
    r_ += by * streams() * e;
    xn_ += by * ed;
    fo_ += by * ed;
    rl_ += by * n_expert_;
    xq_ = (uint8_t*) xq_ + by * (ptrdiff_t) kernels::native_q8_1_bytes((int) ed);
    h_rl_ += by * n_expert_;
    h_x_ += by * ed;
    h_cpu_ += by * ed;
    at_ += by * 2;
    pos_ += by;
    if (tok_) tok_ += by;
}

// Pinned memory for n rows of the residual on their way to the next card.
float* Engine::pass_rows(int n) {
    if (h_pass_rows_ < n) {
        hfree(h_pass_);
        h_pass_ = nullptr;
        h_pass_rows_ = std::max(n, rows_);
        h_pass_ = (float*) hmalloc((size_t) h_pass_rows_ * streams() * n_embd_ * sizeof(float), "pinned memory");
    }
    return h_pass_;
}

// The n rows of the residual a call from `pos` leaves in r_, to the next card, which reads them for its layers.
void Engine::hand_on(int64_t pos, int n, float* h) {
    ck(cudaMemcpyAsync(h, r_, (size_t) n * streams() * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "the next card");
    ck(cudaStreamSynchronize(cs(st_)), "the next card");
    next_->pass_ = h;
    next_->pass_at_ = pos;
}

void Engine::eval(const int32_t* tokens, int n, bool want_logits) {
    MapPause map_pause(*this);
    OnCard here(device_, split_);
    static const int env_prof = [] { const char* v = std::getenv("STRATA_POLY_PROFILE"); return v ? std::atoi(v) : 0; }();
    const bool dec_prof = (env_prof == 2 && !opt_.graphs && n == 1 && want_logits);
    if (dec_prof) { prof_.on = true; prof_.reset(); }
    const Clock::time_point t_dp = dec_prof ? Clock::now() : Clock::time_point{};
    run(tokens, n);
    if (dec_prof) {
        const double tot = ms_since(t_dp);
        std::fprintf(stderr, "dec-prof n=1 total=%.2fms | proj=%.2f conv=%.2f attn=%.2f out=%.2f ffn_in=%.2f tail=%.2f\n",
                     tot, prof_.proj, prof_.conv, prof_.attn, prof_.out, prof_.ffn_in, prof_.tail);
        prof_.on = false;
    }
    if (next_) {
        hand_on(pos_, n, pass_rows(n));
        next_->eval(tokens, n, want_logits);
        pos_ += n;
        stats_.tokens += n;
        return;
    }
    // The model's output: the last token's for the logits, and every token's for the draft block.
    if (want_logits || draft_) {
        const bool replay = opt_.graphs && n == 1 && want_logits && !opt_.dump;
        const int m = draft_ ? n : 1;
        float* h = draft_ ? hn_ + n_embd_ : xn_;
        const auto tail = [&] {
            output_rows(n - m, m, h);
            dbg("out_norm", n_layer_, h, n_embd_);
            if (!want_logits) return;
            lin(output_, h + (size_t) (m - 1) * n_embd_, logits_, 1);
            finish_logits(logits_, 1);
            ck(cudaMemcpyAsync(h_logits_, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "logits");
        };
        if (replay) {
            if (!tail_) tail_ = record(tail);
            ck(cudaGraphLaunch((cudaGraphExec_t) tail_, cs(st_)), "logits graph");
        } else {
            tail();
        }
        if (want_logits) ck(cudaStreamSynchronize(cs(st_)), "eval");
    }
    // behind the logits: the caller has them while the card does this
    if (draft_) draft_rows(tokens, ahead_pos_ == pos_ && tokens[0] == ahead_tok_ ? 1 : 0, n);
    pos_ += n;
    stats_.tokens += n;
}

// A layer for n tokens, as run() hands it to the card when nothing is replayed or printed.
void Engine::layer(int il, int n) {
    Layer& L = layers_[(size_t) il];
    layer_head(L, il, n);
    if (!L.moe) return;
    if (batched(L, n)) {
        moe_rows(L, il, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, il, n);
        if (moe(L, il, n)) moe_add(n);
    }
    layer_tail(L, il, n);
}

void Engine::wait_primo_pre_stage_r0() {
    if (!pre_pending_.active) return;
    if (pre_pending_.r0_done.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(pre_pending_.r0_m);
    pre_pending_.r0_cv.wait(lk, [&] { return pre_pending_.r0_done.load(std::memory_order_acquire); });
}

void Engine::wait_primo_pre_stage() {
    if (!pre_pending_.active) return;
    pre_pending_.active = false;
    pre_pending_.il = -1;
    pre_pending_.m0 = 0;
    pre_pending_.m1 = 0;
    if (pre_stage_) pre_stage_->wait();
}

bool Engine::primo_defer_cached_ok(const Layer& L, bool host) const {
    static const bool env_defer_cached = [] {
        const char* v = std::getenv("STRATA_PRIMO_DEFER_CACHED");
        return !v || v[0] != '0';
    }();
    const bool guard = half_sum_guard_ && !L.f32rows && Mmq::half_sums((int) L.d_type);
    return env_defer_cached && !L.f32rows && host && !guard && !situ_on_;
}

void Engine::launch_primo_pre_stage(int il_at, int n, bool host, void* ev_s0, void* ev_s1) {
    static const bool env_pre_stage = [] {
        const char* v = std::getenv("STRATA_PRIMO_PRE_STAGE");
        return !v || v[0] != '0';
    }();
    int rm_mode = 1;
    if (const char* v = std::getenv("STRATA_PRIMO_ROUND_MAJOR"); v && *v) rm_mode = std::atoi(v);
    if (rm_mode == 0 || !env_pre_stage || !pool_ || !ev_free_ || shares_memory() || n < 2048 || pre_pending_.active)
        return;
    if (il_at < lo_ || il_at >= hi_ || !mmq_ || !stage_ || all_cached()) return;
    Layer& L_at = layers_[(size_t) il_at];
    if (!L_at.moe) return;
    const int il = expert_layer(il_at);
    Layer& L = layers_[(size_t) il];
    if (L.cpu_only && !L.f32rows) return;
    if (!batched(L_at, n)) return;
    const size_t step = L.gu_step, exp_bytes = step + L.d_bytes;
    if (exp_bytes == 0 || stage_bytes_ < exp_bytes) return;
    const int per_round_full = (int) (stage_bytes_ / exp_bytes);
    int n_uncached = 0;
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) ++n_uncached;
    if (n_uncached < 16) return;
    const size_t guard_tail = pad(256 + kTail);
    const size_t half_bytes = stage_bytes_ > guard_tail ? ((stage_bytes_ - guard_tail) / 2) & ~size_t(255) : 0;
    const int per_half = (int) (half_bytes / exp_bytes);
    const bool pp = per_half >= 2;
    const int per_round = pp ? per_half : std::max(1, per_round_full);

    if (!stagers_) stagers_ = std::make_unique<Workers>(4);
    if (!pre_stage_) pre_stage_ = std::make_unique<PreStage>();
    const int m0 = std::min(per_round, n_uncached);
    const int m1 = (pp && n_uncached > m0) ? std::min(per_round, n_uncached - m0) : 0;
    pre_pending_.exps.clear();
    pre_pending_.exps.reserve((size_t) (m0 + m1));
    pre_pending_.in_pre.assign((size_t) n_expert_, 0);
    // Prioritize DISK-resident uncached experts first in Round 0 so slow NVMe reads overlap 100% behind
    // non-MoE layers + Stage 1 + Stage 2 cached MoE; then immediately continue into Round 1 (slot_buf[1])
    // so both halves of stage_wide_ (100% of a NemoChonk layer!) finish behind Stage 1 + cached + Round 0 MMQ!
    for (int e = 0; e < n_expert_ && (int) pre_pending_.exps.size() < m0; ++e) {
        if (!L.slot[(size_t) e] && !pool_has(il, e) &&
            !is_kept_warm((size_t) il * (size_t) n_expert_ + (size_t) e)) {
            pre_pending_.exps.push_back(e);
            pre_pending_.in_pre[(size_t) e] = 1;
        }
    }
    for (int e = 0; e < n_expert_ && (int) pre_pending_.exps.size() < m0; ++e) {
        if (!L.slot[(size_t) e] && !pre_pending_.in_pre[(size_t) e]) {
            pre_pending_.exps.push_back(e);
            pre_pending_.in_pre[(size_t) e] = 1;
        }
    }
    std::sort(pre_pending_.exps.begin(), pre_pending_.exps.end());
    if (m1 > 0) {
        const size_t r1_beg = pre_pending_.exps.size();
        for (int e = 0; e < n_expert_ && (int) (pre_pending_.exps.size() - r1_beg) < m1; ++e) {
            if (!L.slot[(size_t) e] && !pre_pending_.in_pre[(size_t) e]) {
                pre_pending_.exps.push_back(e);
                pre_pending_.in_pre[(size_t) e] = 1;
            }
        }
        std::sort(pre_pending_.exps.begin() + (ptrdiff_t) r1_beg, pre_pending_.exps.end());
    }
    pre_pending_.il = il_at;
    pre_pending_.m0 = m0;
    pre_pending_.m1 = m1;
    pre_pending_.pool_cap.clear();
    // Zero-I/O free-slot RAM pool warmup for no_gate_ (NemoChonk): capture newly disk-read experts from
    // Round 0 & Round 1 straight from L3-hot h_stage_ into empty private pool_ slots (balanced across layers)!
    if (no_gate_ && pool_ && owns_experts((size_t) il)) {
        const size_t ne = (size_t) n_expert_;
        PoolSize& z = pool_sizes_[pool_size_of_[(size_t) il]];
        const size_t target_layer = std::max<size_t>(1, z.n / (size_t) std::max(1, n_owned_moe_));
        size_t in_layer = 0;
        for (int e = 0; e < n_expert_; ++e)
            if (pool_of_[(size_t) il * ne + (size_t) e] >= 0) ++in_layer;
        if (in_layer < target_layer) {
            // Pace zero-I/O pool warmup per prompt (~128 experts/layer on multi-call prompts) so pool_ fills
            // cleanly without triggering a single-prompt page-fault + Standby-RAM eviction cliff.
            const size_t max_per_prompt = size_t(128);
            size_t want_more = std::min(target_layer - in_layer, max_per_prompt);
            pre_pending_.pool_cap.assign(ne, -1);
            size_t placed = 0;
            size_t scan = 0;
            for (int32_t e : pre_pending_.exps) {
                if (placed >= want_more) break;
                const size_t x = (size_t) il * ne + (size_t) e;
                if (pool_of_[x] >= 0 || kept_[x]) continue;
                size_t found = SIZE_MAX;
                while (scan < z.n) {
                    const size_t v = z.first + (z.hand++ % z.n);
                    ++scan;
                    if (pool_who_[v] < 0 && !pool_pin_[v] && pool_state_[v].load(std::memory_order_acquire) == 0) {
                        found = v;
                        break;
                    }
                }
                if (found == SIZE_MAX) break;
                pool_who_[found] = (int64_t) x;
                pool_of_[x] = (int32_t) found;
                pool_prot_[found] = 0;
                pool_state_[found].store(2, std::memory_order_release);
                pool_tick_[found] = pool_now_;
                pool_ref_[found] = 1;
                pre_pending_.pool_cap[(size_t) e] = (int32_t) found;
                ++placed;
            }
            if (placed == 0) pre_pending_.pool_cap.clear();
        }
    }
    pre_pending_.r0_done.store(false, std::memory_order_release);
    pre_pending_.active = true;
    // Only use workers_ when Stage 1 is guaranteed to defer cached MoE (so workers_ is idle during non-MoE & Stage 1).
    const bool use_alone = !primo_defer_cached_ok(L, host);
    uint8_t* const sbuf0 = stage_;
    uint8_t* const sbuf1 = pp ? stage_ + half_bytes + guard_tail : stage_;
    const int32_t* const pcap = pre_pending_.pool_cap.empty() ? nullptr : pre_pending_.pool_cap.data();
    void* const wait0 = ev_s0 ? ev_s0 : ev_free_;
    void* const wait1 = ev_s1 ? ev_s1 : nullptr;
    pre_stage_->go([this, sbuf0, sbuf1, m0, m1, &L, il, use_alone, pcap, wait0, wait1] {
        struct R0Notify {
            Engine* eng;
            int il;
            PendingPreStage& p;
            bool done = false;
            void signal() {
                if (done) return;
                done = true;
                {
                    std::lock_guard<std::mutex> lk(p.r0_m);
                    p.r0_done.store(true, std::memory_order_release);
                }
                p.r0_cv.notify_all();
            }
            ~R0Notify() {
                signal();
                if (eng && !p.pool_cap.empty()) {
                    const size_t ne = (size_t) eng->n_expert_;
                    for (size_t e = 0; e < p.pool_cap.size(); ++e) {
                        const int32_t vi = p.pool_cap[e];
                        if (vi < 0) continue;
                        const size_t v = (size_t) vi;
                        if (eng->pool_state_[v].load(std::memory_order_acquire) != 0) {
                            const size_t x = (size_t) il * ne + e;
                            if (eng->pool_of_[x] == vi) eng->pool_of_[x] = -1;
                            if (eng->pool_who_[v] == (int64_t) x) eng->pool_who_[v] = -1;
                            eng->pool_tick_[v] = eng->pool_ref_[v] = 0;
                            eng->pool_state_[v].store(0, std::memory_order_release);
                        }
                    }
                }
            }
        } r0_notify{this, il, pre_pending_};
        ck(cudaSetDevice(device_), "primo pre-stage device");
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) wait0, 0), "primo pre-stage");
        stage_to(sbuf0, L, pre_pending_.exps.data(), m0, up_, use_alone, pcap);
        ck(cudaEventRecord((cudaEvent_t) ev_pp_up_[0], cs(up_)), "primo pre-stage");
        r0_notify.signal();
        if (m1 > 0) {
            if (wait1) ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) wait1, 0), "primo pre-stage r1 wait");
            stage_to(sbuf1, L, pre_pending_.exps.data() + m0, m1, up_, use_alone, pcap);
            ck(cudaEventRecord((cudaEvent_t) ev_pp_up_[1], cs(up_)), "primo pre-stage r1");
        }
    });
}

// Primo Round-Major + Ping-Pong Multi-Round MoE Prefill (with native sm_80+ BF16 TC GEMM + cached BF16 support).
bool Engine::primo_round_major_layer(int il_at, const int32_t* tokens, int n, int64_t pos0, const Mark* marks,
                                     bool host, float* r0, size_t part, size_t r_row, size_t r_bytes, bool last_turn,
                                     int& pending_tail_il) {
    int mode = 1;
    if (const char* v = std::getenv("STRATA_PRIMO_ROUND_MAJOR"); v && *v) mode = std::atoi(v);
    if (mode == 0) return false;
    const int n_calls = (int) calls_.size();
    if (n_calls < 2 || il_at >= n_layer_ || !mmq_ || !stage_ || all_cached()) return false;

    Layer& L_at = layers_[(size_t) il_at];
    if (!L_at.moe) return false;
    const int il = expert_layer(il_at);
    Layer& L = layers_[(size_t) il];
    if (L.cpu_only && !L.f32rows) return false;
    if (!batched(L_at, n)) return false;

    const size_t step = L.gu_step, exp_bytes = step + L.d_bytes;
    if (exp_bytes == 0 || stage_bytes_ < exp_bytes) return false;
    const int per_round_full = (int) (stage_bytes_ / exp_bytes);
    int n_uncached = 0;
    for (int e = 0; e < n_expert_; ++e)
        if (!L.slot[(size_t) e]) ++n_uncached;
    if (n_uncached == 0) return false;
    if (mode < 2) {
        // Round-major stages each uncached expert once across all calls (with ping-pong overlap) and coalesces calls
        // into larger GEMM / MMQ batches.  Fire whenever uncached experts exceed one staging round OR whenever
        // avoiding (n_calls - 1) redundant expert re-stages saves more PCIe/memory traffic than xn_/fo_ staging.
        if (L.f32rows) {
            if (n_uncached < 8 && n_uncached <= per_round_full) return false;
        } else {
            if (n_uncached <= per_round_full && !(pool_ != nullptr && n_uncached >= 16)) return false;
        }
    }

    // Split stage_ into two non-overlapping halves for ping-pong overlap when each half holds >= 2 experts.
    const size_t guard_tail = pad(256 + kTail);
    const size_t half_bytes = stage_bytes_ > guard_tail ? ((stage_bytes_ - guard_tail) / 2) & ~size_t(255) : 0;
    const int per_half = (int) (half_bytes / exp_bytes);
    const bool pp = per_half >= 2;
    const int per_round = pp ? per_half : std::max(1, per_round_full);
    uint8_t* const slot_buf[2] = {stage_, pp ? stage_ + half_bytes + guard_tail : stage_};

    const int ed = moe_dim();
    const TailCarry carry = tail_carry();
    if (h_pm_rows_ < n) {
        hfree(h_pm_xn_);
        hfree(h_pm_fo_);
        hfree(h_pm_carry_);
        h_pm_xn_ = h_pm_fo_ = h_pm_carry_ = nullptr;
        h_pm_carry_w_ = 0;
        h_pm_rows_ = std::min(read_rows_, (n + 1023) / 1024 * 1024);
        const size_t bytes = (size_t) h_pm_rows_ * (size_t) ed * sizeof(float);
        h_pm_xn_ = (float*) hmalloc(bytes, "primo round-major xn");
        h_pm_fo_ = (float*) hmalloc(bytes, "primo round-major fo");
    }
    if (carry.width > 0 && (h_pm_carry_w_ < carry.width || !h_pm_carry_)) {
        hfree(h_pm_carry_);
        h_pm_carry_ = nullptr;
        h_pm_carry_w_ = carry.width;
        h_pm_carry_ = (float*) hmalloc((size_t) h_pm_rows_ * (size_t) h_pm_carry_w_ * sizeof(float),
                                       "primo round-major carry");
    }
    const size_t need_tab_ints = (size_t) 3 * (size_t) n * (size_t) n_used_ +
                                 (size_t) n_calls * (size_t) kClasses * ((size_t) n_expert_ + 4) + (size_t) n + 16;
    const size_t need_tab_bytes = need_tab_ints * sizeof(int32_t);
    if (h_pm_tab_bytes_ < need_tab_bytes) {
        hfree(h_pm_tab_[0]);
        hfree(h_pm_tab_[1]);
        h_pm_tab_[0] = h_pm_tab_[1] = nullptr;
        h_pm_tab_bytes_ = (need_tab_bytes + 65535) & ~size_t(65535);
        h_pm_tab_[0] = (int32_t*) hmalloc(h_pm_tab_bytes_, "primo round-major tab");
        h_pm_tab_[1] = (int32_t*) hmalloc(h_pm_tab_bytes_, "primo round-major tab");
    }

    const auto home = [&](int c) { return h_res_ + (size_t) calls_[(size_t) c].at * r_row; };
    const auto half = [&](int c) { return r0 + (size_t) (host ? c % 2 : c) * part; };
    const auto fetch = [&](int c) {
        ck(cudaMemcpyAsync(half(c), home(c), (size_t) calls_[(size_t) c].m * r_bytes, cudaMemcpyHostToDevice, cs(rs_)),
           "read");
        ck(cudaEventRecord((cudaEvent_t) ev_in_[c % 2], cs(rs_)), "read");
    };

    if (host) ck(cudaStreamSynchronize(cs(rs_)), "primo round-major");

    const size_t gu2 = L.gu2();
    const float limit = clamp_exp_[(size_t) il];
    const int gt = (int) L.gu_type, ut = (int) L.u_type, dt = (int) L.d_type;
    const bool guard = half_sum_guard_ && !L.f32rows && Mmq::half_sums(dt);
    const int64_t ff = n_ff_exp_, ff2 = L.no_gate ? ff : 2 * ff;
    const int64_t gu_rows = (L.mixed() || L.no_gate) ? ff : ff2;
    const size_t cb_row = (size_t) n_expert_ + 1;

    const bool defer_cached = primo_defer_cached_ok(L, host);
    bool all_deferred = defer_cached;
    const size_t need_ids = (size_t) n * (size_t) n_used_;
    if (defer_cached && h_pm_id_cap_ < need_ids) {
        hfree(h_pm_ids_);
        hfree(h_pm_w_);
        h_pm_ids_ = nullptr;
        h_pm_w_ = nullptr;
        h_pm_id_cap_ = (need_ids + 65535) & ~size_t(65535);
        h_pm_ids_ = (int32_t*) hmalloc(h_pm_id_cap_ * sizeof(int32_t), "primo round-major ids");
        h_pm_w_ = (float*) hmalloc(h_pm_id_cap_ * sizeof(float), "primo round-major w");
    }

    std::vector<int32_t> pm_ids(defer_cached ? 0 : need_ids);
    std::vector<float> pm_w(defer_cached ? 0 : need_ids);
    int32_t* const all_ids = defer_cached ? h_pm_ids_ : pm_ids.data();
    float* const all_w = defer_cached ? h_pm_w_ : pm_w.data();
    std::vector<uint8_t> call_cached(defer_cached ? 0 : (size_t) n_calls * (size_t) n_expert_, 0);
    std::vector<int32_t> uncached_count((size_t) n_expert_, 0);
    std::vector<int32_t> slot_rank((size_t) n_expert_, -1);

    // ---- Async Round-0 Pre-Stage (cross-layer: may already be in flight from previous MoE layer / read() start!) ----
    if (pre_pending_.active && pre_pending_.il != il_at) wait_primo_pre_stage();
    if (!pre_pending_.active) launch_primo_pre_stage(il_at, n, host);
    const bool pre_stage_on = pre_pending_.active && pre_pending_.il == il_at;
    bool pre_launched = pre_stage_on;
    struct WaitGuard {
        Engine* eng;
        bool& active;
        ~WaitGuard() {
            if (active && eng) {
                try { eng->wait_primo_pre_stage(); } catch (...) {}
                active = false;
            }
        }
    } pre_guard{this, pre_launched};

    // ---- Stage 1: per-call (optional deferred tail from prev MoE layer) + layer_head + routing + moe_shared + cached experts ----
    const Clock::time_point t_ps1 = Clock::now();
    if (prof_.on) ++prof_.primo_layers;
    for (int c = 0; c < n_calls; ++c) {
        const Call& call = calls_[(size_t) c];
        const int m = call.m, rr = m * n_used_;
        r_ = half(c);
        pos_ = pos0 + call.at;
        tok_ = tokens + call.at;
        if (host && c >= 2) {
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_in_[c % 2], 0), "primo read wait");
        }
        if (pending_tail_il >= 0) {
            ck(cudaMemcpyAsync(fo_, h_pm_fo_ + (size_t) call.at * (size_t) ed,
                               (size_t) m * (size_t) ed * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
               "primo deferred tail fo");
            layer_tail(layers_[(size_t) pending_tail_il], pending_tail_il, m);
        }

        layer_head(L_at, il_at, m);
        // If save_layer() only reads state updated by layer_head() (e.g. NemoChonk GDP state), save checkpoint marks
        // right here in Stage 1 so Stage 3 tail deferral still fires even when conversation-cache marks are present!
        if (save_layer_after_head() && !last_turn && call.mark >= 0 && marks[call.mark].state) {
            ck(cudaStreamSynchronize(cs(st_)), "primo stage 1 mark");
            save_layer(il_at, pos_ + m, marks[call.mark].state);
        }
        if (batched(L_at, m)) router_scores(L_at, m);
        const bool on_card = route_card(il_at, m, d_ids_, d_wts_);
        int32_t* call_ids = all_ids + (size_t) call.at * (size_t) n_used_;
        float* call_w = all_w + (size_t) call.at * (size_t) n_used_;
        if (defer_cached && on_card) {
            // Fast path: async D2H routing IDs/weights straight to pinned host buffers with ZERO per-call syncs!
            // Cached MoE runs coalesced in Stage 2 (16x larger batches via mul_tab, overlapped with Round-0 I/O!).
            copy2(d_ids_, call_ids, rr, d_wts_, call_w, rr, st_);
            moe_shared(L_at, il_at, m);
            if (host) {
                ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "primo save r ev");
                ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[c % 2], 0), "primo save r wait");
                ck(cudaMemcpyAsync(home(c), half(c), (size_t) m * r_bytes, cudaMemcpyDeviceToHost, cs(rs_)), "primo save r");
                if (c + 2 < n_calls) fetch(c + 2);
            }
            ck(cudaMemcpyAsync(h_pm_xn_ + (size_t) call.at * (size_t) ed, xn_,
                               (size_t) m * (size_t) ed * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "primo save xn");
            if (shared_in_fo())
                ck(cudaMemcpyAsync(h_pm_fo_ + (size_t) call.at * (size_t) ed, fo_,
                                   (size_t) m * (size_t) ed * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
                   "primo save fo");
            if (carry.dev && carry.width > 0)
                ck(cudaMemcpyAsync(h_pm_carry_ + (size_t) call.at * (size_t) carry.width, carry.dev,
                                   (size_t) m * (size_t) carry.width * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
                   "primo save carry");
            continue;
        }
        all_deferred = false;
        if (on_card) {
            copy2(d_ids_, h_ids_, rr, d_wts_, (float*) h_tab_, rr, st_);
        } else {
            ck(cudaMemcpyAsync(h_rl_, rl_, (size_t) m * (size_t) n_expert_ * sizeof(float), cudaMemcpyDeviceToHost,
                               cs(st_)),
               "router");
        }
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L_at, il_at, m);

        const Clock::time_point t0 = Clock::now();
        ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
        stats_.route_wait_ms += ms_since(t0);

        if (on_card) {
            std::copy(h_ids_, h_ids_ + rr, call_ids);
            std::copy((const float*) h_tab_, (const float*) h_tab_ + rr, call_w);
        } else {
            const int parts = std::min(workers_->threads(), (m + kStageRows - 1) / kStageRows);
            workers_->run(parts, [&](int p) {
                float* tmp = route_tmp_.data() + (size_t) p * 2 * (size_t) n_expert_;
                const int end = (int) ((int64_t) m * (p + 1) / parts);
                for (int t = (int) ((int64_t) m * p / parts); t < end; ++t)
                    route(il_at, h_rl_ + (size_t) t * (size_t) n_expert_, tok_ ? tok_[t] : -1,
                          call_ids + (size_t) t * (size_t) n_used_, call_w + (size_t) t * (size_t) n_used_, tmp,
                          nullptr);
            });
        }

        count_.assign((size_t) n_expert_, 0);
        for (int i = 0; i < rr; ++i) {
            const size_t e = (size_t) call_ids[i];
            ++count_[e];
            ++use_[(size_t) il * (size_t) n_expert_ + e];
            if (pool_) prompt_use_[(size_t) il * (size_t) n_expert_ + e] += 1.f;
        }
        if (pool_ && il == first_moe_layer()) prompt_rows_ += m;

        // Live cached experts for this call (after any shrink_cache() inside layer_head()).
        chan_.clear();
        uint8_t* const cc_row = call_cached.data() + (size_t) c * (size_t) n_expert_;
        for (int e = 0; e < n_expert_; ++e) {
            if (L.slot[(size_t) e]) {
                chan_.push_back(e);
                if (count_[(size_t) e] > 0) cc_row[e] = 1;
            } else if (count_[(size_t) e] > 0) {
                uncached_count[(size_t) e] += count_[(size_t) e];
            }
        }
        std::sort(chan_.begin(), chan_.end(),
                  [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
        const int n_chan = (int) chan_.size();

        group_.clear();
        for (int cls = 0; cls < kClasses; ++cls)
            for (const int32_t e : chan_)
                if (count_[(size_t) e] > 0 && tile_class(count_[(size_t) e]) == cls) group_.push_back(e);
        const int n_cached = (int) group_.size();
        int rc = 0;
        for (int g = 0; g < n_cached; ++g) {
            first_[(size_t) group_[(size_t) g]] = rc;
            rc += count_[(size_t) group_[(size_t) g]];
        }
        if (rc > 0) {
            int32_t* h_tok = h_tab_;
            int32_t* h_tok_off = h_tok + rc;
            int32_t* h_row_idx = h_tok_off + (m + 1);
            float* h_row_w = (float*) (h_row_idx + rc);
            int32_t* h_cb = (int32_t*) (h_row_w + rc);

            int csr_at = 0;
            for (int t = 0; t < m; ++t) {
                h_tok_off[t] = csr_at;
                for (int k = 0; k < n_used_; ++k) {
                    const int i = t * n_used_ + k;
                    const size_t e = (size_t) call_ids[i];
                    if (!cc_row[e]) continue;
                    const int row = first_[e]++;
                    h_tok[row] = t;
                    h_row_idx[csr_at] = row;
                    h_row_w[csr_at] = call_w[i];
                    ++csr_at;
                }
            }
            h_tok_off[m] = csr_at;

            for (int cls = 0, at = 0; cls < kClasses; ++cls) {
                int32_t* b = h_cb + (size_t) cls * cb_row;
                for (int j = 0; j < n_chan; ++j) {
                    b[j] = at;
                    const int rows_e = count_[(size_t) chan_[(size_t) j]];
                    if (rows_e > 0 && tile_class(rows_e) == cls) at += rows_e;
                }
                b[n_chan] = at;
            }
            const size_t tab_ints = (size_t) 3 * (size_t) rc + (size_t) (m + 1) + (size_t) kClasses * cb_row;
            ck(cudaMemcpyAsync(tab_, h_tab_, tab_ints * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "primo cached tab");

            const int32_t* d_tok = tab_;
            const int32_t* d_tok_off = d_tok + rc;
            const int32_t* d_row_idx = d_tok_off + (m + 1);
            const float* d_row_w = (const float*) (d_row_idx + rc);
            const int32_t* d_cb = (const int32_t*) (d_row_w + rc);

            if (L.f32rows) {
                gather_rows(xn_, d_tok, dx_, n_embd_, rc, st_);
                if (bf16_x_) f32_to_bf16(dx_, bf16_x_, (size_t) rc * (size_t) n_embd_, st_);
                else round_bf16(dx_, (size_t) rc * (size_t) n_embd_, st_);
                int at_g = 0;
                for (int g = 0; g < n_cached; ++g) {
                    const size_t e = (size_t) group_[(size_t) g];
                    const int rows_g = count_[e];
                    const uint16_t* sl = (const uint16_t*) L.slot[e];
                    if (bf16_x_) {
                        gemm_bf16(blas_, sl, bf16_x_ + (size_t) at_g * (size_t) n_embd_,
                                  gu_ + (size_t) at_g * (size_t) ff2, n_embd_, (int) gu_rows, (int) gu_rows, rows_g);
                    } else {
                        primo::bf16_to_f32_vec(sl, wf_, (size_t) gu_rows * (size_t) n_embd_, st_);
                        gemm_f32(blas_, wf_, dx_ + (size_t) at_g * (size_t) n_embd_,
                                 gu_ + (size_t) at_g * (size_t) ff2, n_embd_, (int) gu_rows, (int) gu_rows, rows_g);
                    }
                    at_g += rows_g;
                }
            } else {
                const bool share_mqu = L.mixed() && Mmq::q8_layout(ut) == Mmq::q8_layout(gt);
                void* const mqu_ptr = share_mqu ? mq_ : mqu_;
                Mmq::quantize(xn_, d_tok, mq_, gt, ed, ed, rc, st_);
                if (L.mixed() && !share_mqu) Mmq::quantize(xn_, d_tok, mqu_, ut, ed, ed, rc, st_);

                auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
                runs_.clear();
                for (int j = 0; j < n_chan;) {
                    int run_m = 1, most[kClasses] = {}, first_c[kClasses], last_c[kClasses];
                    for (int cls = 0; cls < kClasses; ++cls) { first_c[cls] = j + n_chan; last_c[cls] = -1; }
                    while (j + run_m < n_chan && slot_of(j + run_m) == slot_of(j + run_m - 1) + L.slot_bytes) ++run_m;
                    for (int i = j; i < j + run_m; ++i) {
                        const int rows_e = count_[(size_t) chan_[(size_t) i]];
                        if (rows_e > 0) {
                            const int cls = tile_class(rows_e);
                            most[cls] = std::max(most[cls], rows_e);
                            first_c[cls] = std::min(first_c[cls], i);
                            last_c[cls] = std::max(last_c[cls], i);
                        }
                    }
                    for (int cls = 0; cls < kClasses; ++cls)
                        if (most[cls] > 0) runs_.push_back({cls, first_c[cls], last_c[cls] - first_c[cls] + 1, most[cls]});
                    j += run_m;
                }
                for (const Run& r : runs_) {
                    const int32_t* b = d_cb + (size_t) r.c * cb_row + r.j;
                    mmq_->mul(slot_of(r.j), gt, gu_rows, ed, L.slot_bytes, r.m, mq_, b, iota_, rc, r.most, gu_, ff2,
                              st_);
                    if (L.mixed())
                        mmq_->mul(slot_of(r.j) + L.gu_bytes, ut, ff, ed, L.slot_bytes, r.m, mqu_ptr, b, iota_, rc, r.most,
                                  gu_ + ff, ff2, st_);
                }
            }
            bool fused = false;
            if (!L.f32rows && !guard) {
                if (L.no_gate) {
                    fused = Mmq::quantize_relu_sqr(gu_, mq2_, dt, ff, rc, relu_sqr_clamp_, st_);
                } else if (situ_on_) {
                    if (n_cached > ink::kSituGroups)
                        throw std::logic_error("primo_round_major_layer: more cached experts than SITU's groups");
                    Mmq::SituGroups sg{};
                    sg.n = n_cached;
                    int at = 0;
                    for (int g = 0; g < n_cached; ++g) {
                        const size_t e = (size_t) group_[(size_t) g];
                        sg.start[g] = at;
                        sg.scale[g] = L.gu_scale.empty() ? 1.f : L.gu_scale[e];
                        at += count_[e];
                    }
                    sg.start[sg.n] = rc;
                    fused = Mmq::quantize_situ(gu_, mq2_, dt, ff, rc, sg, situ_.beta, situ_.linear_beta, st_);
                } else if (gelu_) {
                    fused = Mmq::quantize_geglu(gu_, mq2_, dt, ff, rc, st_);
                } else {
                    fused = Mmq::quantize_swiglu(gu_, mq2_, dt, ff, rc, limit, st_);
                }
            }
            if (!fused) {
                if (L.no_gate) {
                    relu_sqr_clamp(gu_, hx_, (int64_t) rc * n_ff_exp_, relu_sqr_clamp_, st_);
                } else if (situ_on_) {
                    if (n_cached > ink::kSituGroups)
                        throw std::logic_error("primo_round_major_layer: more cached experts than SITU's groups");
                    ink::SituGroups sg{};
                    sg.n = n_cached;
                    int at = 0;
                    for (int g = 0; g < n_cached; ++g) {
                        const size_t e = (size_t) group_[(size_t) g];
                        sg.start[g] = at;
                        sg.scale[g] = L.gu_scale.empty() ? 1.f : L.gu_scale[e];
                        at += count_[e];
                    }
                    sg.start[sg.n] = rc;
                    ink::situ_rows(gu_, hx_, n_ff_exp_, rc, sg, situ_.beta, situ_.linear_beta, st_);
                } else if (gelu_) {
                    geglu_rows(gu_, hx_, n_ff_exp_, rc, st_);
                } else {
                    swiglu_clamp_rows(gu_, hx_, n_ff_exp_, rc, limit, st_);
                }
                if (guard) guard_half_sums(hx_, ff, n_ff_exp_, rc, hf_, st_);
            }
            if (L.f32rows) {
                if (bf16_x_) f32_to_bf16(hx_, bf16_x_, (size_t) rc * (size_t) ff, st_);
                else round_bf16(hx_, (size_t) rc * (size_t) ff, st_);
                int at_g = 0;
                for (int g = 0; g < n_cached; ++g) {
                    const size_t e = (size_t) group_[(size_t) g];
                    const int rows_g = count_[e];
                    const uint16_t* sl = (const uint16_t*) (L.slot[e] + gu2);
                    if (bf16_x_) {
                        gemm_bf16(blas_, sl, bf16_x_ + (size_t) at_g * (size_t) ff,
                                  dx_ + (size_t) at_g * (size_t) ed, (int) ff, ed, ed, rows_g);
                    } else {
                        primo::bf16_to_f32_vec(sl, wf_, (size_t) ed * (size_t) ff, st_);
                        gemm_f32(blas_, wf_, hx_ + (size_t) at_g * (size_t) ff,
                                 dx_ + (size_t) at_g * (size_t) ed, (int) ff, ed, ed, rows_g);
                    }
                    at_g += rows_g;
                }
            } else {
                if (!fused) Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
                auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
                for (const Run& r : runs_) {
                    const int32_t* b = d_cb + (size_t) r.c * cb_row + r.j;
                    mmq_->mul(slot_of(r.j) + gu2, dt, ed, ff, L.slot_bytes, r.m, mq2_, b, iota_, rc, r.most, dx_,
                              ed, st_);
                }
                if (guard) scale_rows(dx_, ed, ed, rc, iota_, hf_, false, st_);
            }
            primo::moe_round_accum(dx_, d_tok_off, d_row_idx, d_row_w, fo_, ed, m, st_);
            stats_.batch_cached += rc;
        }

        if (host) {
            ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "primo save r ev");
            ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[c % 2], 0), "primo save r wait");
            ck(cudaMemcpyAsync(home(c), half(c), (size_t) m * r_bytes, cudaMemcpyDeviceToHost, cs(rs_)), "primo save r");
            if (c + 2 < n_calls) fetch(c + 2);
        }
        ck(cudaMemcpyAsync(h_pm_xn_ + (size_t) call.at * (size_t) ed, xn_,
                           (size_t) m * (size_t) ed * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "primo save xn");
        ck(cudaMemcpyAsync(h_pm_fo_ + (size_t) call.at * (size_t) ed, fo_,
                           (size_t) m * (size_t) ed * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "primo save fo");
        if (carry.dev && carry.width > 0)
            ck(cudaMemcpyAsync(h_pm_carry_ + (size_t) call.at * (size_t) carry.width, carry.dev,
                               (size_t) m * (size_t) carry.width * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "primo save carry");
    }
    if (host) ck(cudaStreamSynchronize(cs(rs_)), "primo stage 1 rs");
    ck(cudaStreamSynchronize(cs(st_)), "primo stage 1");
    pending_tail_il = -1;
    if (prof_.on) prof_.primo_s1 += ms_since(t_ps1);

    // ---- Stage 2: (optional coalesced cached MoE overlapped with Round-0 I/O) + round-major ping-pong staged MoE ----
    const Clock::time_point t_ps2 = Clock::now();
    std::vector<int32_t> cached_exps;
    if (all_deferred) {
        count_.assign((size_t) n_expert_, 0);
        const size_t total_r = (size_t) n * (size_t) n_used_;
        for (size_t i = 0; i < total_r; ++i) {
            const size_t e = (size_t) all_ids[i];
            ++count_[e];
            ++use_[(size_t) il * (size_t) n_expert_ + e];
            if (pool_) prompt_use_[(size_t) il * (size_t) n_expert_ + e] += 1.f;
        }
        if (pool_ && il == first_moe_layer()) prompt_rows_ += n;
        for (int e = 0; e < n_expert_; ++e) {
            if (count_[(size_t) e] == 0) continue;
            if (L.slot[(size_t) e]) cached_exps.push_back(e);
            else uncached_count[(size_t) e] = count_[(size_t) e];
        }
        if (L.tab) {
            std::sort(cached_exps.begin(), cached_exps.end(), [&](int32_t a, int32_t b) {
                const int ca = tile_class(count_[(size_t) a]), cb = tile_class(count_[(size_t) b]);
                return ca != cb ? ca < cb : L.slot[(size_t) a] < L.slot[(size_t) b];
            });
        } else {
            std::sort(cached_exps.begin(), cached_exps.end(),
                      [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
        }
    }

    // When host == true, Stage 1 already saved all calls' residual streams into h_res_, so r0 (2 * part floats)
    // is completely idle during Stage 2.  Pin fo_ (and xn_ when both fit) inside r0 for the entire Stage 2 pass!
    const size_t r0_bytes = 2 * part * sizeof(float);
    const size_t all_e_bytes = (size_t) n * (size_t) ed * sizeof(float);
    const bool r_has_fo = host && all_e_bytes <= r0_bytes;
    const bool r_has_xn = r_has_fo && 2 * all_e_bytes <= r0_bytes;
    float* const dev_fo_all = r_has_fo ? r0 : nullptr;
    float* const dev_xn_all = r_has_xn ? r0 + (size_t) n * (size_t) ed : nullptr;
    bool dev_all_loaded = false;
    auto init_dev_all = [&] {
        if (dev_all_loaded) return;
        dev_all_loaded = true;
        if (all_deferred && !shared_in_fo()) {
            if (r_has_fo) ck(cudaMemsetAsync(dev_fo_all, 0, all_e_bytes, cs(st_)), "primo zero fo all");
            else std::memset(h_pm_fo_, 0, all_e_bytes);
        } else if (r_has_fo) {
            ck(cudaMemcpyAsync(dev_fo_all, h_pm_fo_, all_e_bytes, cudaMemcpyHostToDevice, cs(st_)), "primo load fo all");
        }
        if (r_has_xn)
            ck(cudaMemcpyAsync(dev_xn_all, h_pm_xn_, all_e_bytes, cudaMemcpyHostToDevice, cs(st_)), "primo load xn all");
    };

    // Launch coalesced cached MoE BEFORE waiting for pre_stage_->wait(), overlapping 100% of cached GPU compute
    // with Round-0 NVMe/RAM staging on pre_stage_!
    bool ran_cached_s2 = false;
    if (all_deferred && !cached_exps.empty()) {
        init_dev_all();
        const int cm = (int) cached_exps.size();
        std::fill(slot_rank.begin(), slot_rank.end(), -1);
        for (int j = 0; j < cm; ++j) slot_rank[(size_t) cached_exps[(size_t) j]] = j;
        int32_t* tab_cur = h_pm_tab_[1];
        std::vector<int32_t> local_cnt((size_t) cm), local_first((size_t) cm);
        const int cap_rows = rows_ * n_used_;
        for (int c_beg = 0; c_beg < n_calls;) {
            int c_end = c_beg, sub_tok = 0, sub_rows = 0;
            std::fill(local_cnt.begin(), local_cnt.end(), 0);
            while (c_end < n_calls) {
                const Call& call = calls_[(size_t) c_end];
                const int m = call.m, rr = m * n_used_;
                const int32_t* call_ids = all_ids + (size_t) call.at * (size_t) n_used_;
                int add_rows = 0;
                for (int i = 0; i < rr; ++i)
                    if (slot_rank[(size_t) call_ids[i]] >= 0) ++add_rows;
                if (c_end > c_beg && (sub_tok + m > cap_rows || sub_rows + add_rows > cap_rows)) break;
                for (int i = 0; i < rr; ++i) {
                    const int j = slot_rank[(size_t) call_ids[i]];
                    if (j >= 0) ++local_cnt[(size_t) j];
                }
                sub_tok += m;
                sub_rows += add_rows;
                ++c_end;
            }
            if (sub_rows == 0) { c_beg = c_end; continue; }
            const int tok_beg = calls_[(size_t) c_beg].at;
            const bool use_cls = !L.tab;
            const size_t n_b_cls = use_cls ? (size_t) kClasses : 1;
            const size_t b_ints = n_b_cls * (size_t) (cm + 1);
            int32_t* h_tok = tab_cur;
            int32_t* h_bounds = h_tok + sub_rows;
            int32_t* h_tok_off = h_bounds + b_ints;
            int32_t* h_row_idx = h_tok_off + (sub_tok + 1);
            float* h_row_w = (float*) (h_row_idx + sub_rows);
            const size_t slice_ints = (size_t) 3 * (size_t) sub_rows + b_ints + (size_t) (sub_tok + 1);
            tab_cur += slice_ints;
            int at = 0;
            if (use_cls) {
                for (int cls = 0; cls < kClasses; ++cls) {
                    int32_t* b = h_bounds + (size_t) cls * (size_t) (cm + 1);
                    for (int j = 0; j < cm; ++j) {
                        b[j] = at;
                        const int rc_j = local_cnt[(size_t) j];
                        if (rc_j > 0 && tile_class(rc_j) == cls) {
                            local_first[(size_t) j] = at;
                            at += rc_j;
                        }
                    }
                    b[cm] = at;
                }
            } else {
                for (int j = 0; j < cm; ++j) {
                    h_bounds[j] = at;
                    local_first[(size_t) j] = at;
                    at += local_cnt[(size_t) j];
                }
                h_bounds[cm] = at;
            }
            int csr_at = 0;
            for (int c = c_beg; c < c_end; ++c) {
                const Call& call = calls_[(size_t) c];
                for (int lt = 0; lt < call.m; ++lt) {
                    const int t = (call.at - tok_beg) + lt;
                    h_tok_off[t] = csr_at;
                    const int32_t* tid = all_ids + (size_t) (call.at + lt) * (size_t) n_used_;
                    const float* tw = all_w + (size_t) (call.at + lt) * (size_t) n_used_;
                    for (int k = 0; k < n_used_; ++k) {
                        const int j = slot_rank[(size_t) tid[k]];
                        if (j < 0) continue;
                        const int row = local_first[(size_t) j]++;
                        h_tok[row] = t;
                        h_row_idx[csr_at] = row;
                        h_row_w[csr_at] = tw[k];
                        ++csr_at;
                    }
                }
            }
            h_tok_off[sub_tok] = csr_at;
            ck(cudaMemcpyAsync(tab_, h_tok, slice_ints * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
               "primo cached tab");
            const int32_t* d_tok = tab_;
            const int32_t* d_bounds = d_tok + sub_rows;
            const int32_t* d_tok_off = d_bounds + b_ints;
            const int32_t* d_row_idx = d_tok_off + (sub_tok + 1);
            const float* d_row_w = (const float*) (d_row_idx + sub_rows);
            const float* x_src = r_has_xn ? (dev_xn_all + (size_t) tok_beg * (size_t) ed) : dx_;
            if (!r_has_xn)
                ck(cudaMemcpyAsync(dx_, h_pm_xn_ + (size_t) tok_beg * (size_t) ed,
                                   (size_t) sub_tok * (size_t) ed * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "primo cached load xn");
            Mmq::quantize(x_src, d_tok, mq_, gt, ed, ed, sub_rows, st_);
            if (L.mixed() && ut != gt) Mmq::quantize(x_src, d_tok, mqu_, ut, ed, ed, sub_rows, st_);
            void* const mqu_ptr = ut == gt ? mq_ : mqu_;
            auto run_cached_mmq = [&](bool down) {
                if (L.tab) {
                    for (int g0 = 0; g0 < cm; g0 += Mmq::kTab) {
                        const int m_tab = std::min(Mmq::kTab, cm - g0);
                        const void* tab_p[Mmq::kTab];
                        const void* tab_u[Mmq::kTab];
                        int most = 0;
                        for (int k = 0; k < m_tab; ++k) {
                            const uint8_t* sl = L.slot[(size_t) cached_exps[(size_t) (g0 + k)]];
                            tab_p[k] = sl + (down ? gu2 : 0);
                            tab_u[k] = sl + L.gu_bytes;
                            most = std::max(most, local_cnt[(size_t) (g0 + k)]);
                        }
                        if (most > 0) {
                            const bool ok = down
                                ? mmq_->mul_tab(tab_p, dt, ed, ff, m_tab, mq2_, d_bounds + g0, iota_, sub_rows, most,
                                                dx_, ed, st_)
                                : mmq_->mul_tab(tab_p, gt, gu_rows, ed, m_tab, mq_, d_bounds + g0, iota_, sub_rows,
                                                most, gu_, ff2, st_);
                            if (!ok) throw std::runtime_error("mmq: cached mul_tab failed");
                            if (!down && L.mixed()) {
                                if (!mmq_->mul_tab(tab_u, ut, ff, ed, m_tab, mqu_ptr, d_bounds + g0, iota_, sub_rows,
                                                   most, gu_ + ff, ff2, st_))
                                    throw std::runtime_error("mmq: cached up mul_tab failed");
                            }
                        }
                    }
                } else {
                    for (int j0 = 0; j0 < cm;) {
                        int m_run = 1;
                        int most[kClasses] = {}, first_c[kClasses], last_c[kClasses];
                        for (int cls = 0; cls < kClasses; ++cls) { first_c[cls] = j0 + cm; last_c[cls] = -1; }
                        const uint8_t* base = L.slot[(size_t) cached_exps[(size_t) j0]];
                        while (j0 + m_run < cm &&
                               L.slot[(size_t) cached_exps[(size_t) (j0 + m_run)]] == base + (size_t) m_run * L.slot_bytes)
                            ++m_run;
                        for (int i = j0; i < j0 + m_run; ++i) {
                            const int rc_i = local_cnt[(size_t) i];
                            if (rc_i > 0) {
                                const int cls = tile_class(rc_i);
                                most[cls] = std::max(most[cls], rc_i);
                                first_c[cls] = std::min(first_c[cls], i);
                                last_c[cls] = std::max(last_c[cls], i);
                            }
                        }
                        for (int cls = 0; cls < kClasses; ++cls) {
                            if (most[cls] == 0) continue;
                            const int f = first_c[cls], cnt = last_c[cls] - f + 1;
                            const uint8_t* p = L.slot[(size_t) cached_exps[(size_t) f]];
                            const int32_t* b = d_bounds + (size_t) cls * (size_t) (cm + 1) + f;
                            if (down) {
                                mmq_->mul(p + gu2, dt, ed, ff, L.slot_bytes, cnt, mq2_, b, iota_,
                                          sub_rows, most[cls], dx_, ed, st_);
                            } else {
                                mmq_->mul(p, gt, gu_rows, ed, L.slot_bytes, cnt, mq_, b, iota_,
                                          sub_rows, most[cls], gu_, ff2, st_);
                                if (L.mixed())
                                    mmq_->mul(p + L.gu_bytes, ut, ff, ed, L.slot_bytes, cnt, mqu_ptr, b, iota_,
                                              sub_rows, most[cls], gu_ + ff, ff2, st_);
                            }
                        }
                        j0 += m_run;
                    }
                }
            };
            run_cached_mmq(false);
            bool fused_c = false;
            if (L.no_gate) {
                fused_c = Mmq::quantize_relu_sqr(gu_, mq2_, dt, ff, sub_rows, relu_sqr_clamp_, st_);
                if (!fused_c) relu_sqr_clamp(gu_, hx_, (int64_t) sub_rows * n_ff_exp_, relu_sqr_clamp_, st_);
            } else if (gelu_) {
                fused_c = Mmq::quantize_geglu(gu_, mq2_, dt, ff, sub_rows, st_);
                if (!fused_c) geglu_rows(gu_, hx_, n_ff_exp_, sub_rows, st_);
            } else {
                fused_c = Mmq::quantize_swiglu(gu_, mq2_, dt, ff, sub_rows, limit, st_);
                if (!fused_c) swiglu_clamp_rows(gu_, hx_, n_ff_exp_, sub_rows, limit, st_);
            }
            if (!fused_c) Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, sub_rows, st_);
            run_cached_mmq(true);
            if (r_has_fo) {
                primo::moe_round_accum(dx_, d_tok_off, d_row_idx, d_row_w,
                                       dev_fo_all + (size_t) tok_beg * (size_t) ed, ed, sub_tok, st_);
            } else {
                for (int c = c_beg; c < c_end; ++c) {
                    const Call& call = calls_[(size_t) c];
                    const int t_off = call.at - tok_beg;
                    if (h_tok_off[t_off] == h_tok_off[t_off + call.m]) continue;
                    ck(cudaMemcpyAsync(fo_, h_pm_fo_ + (size_t) call.at * (size_t) ed,
                                       (size_t) call.m * (size_t) ed * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                       "primo cached load fo");
                    primo::moe_round_accum(dx_, d_tok_off + t_off, d_row_idx, d_row_w, fo_, ed, call.m, st_);
                    ck(cudaMemcpyAsync(h_pm_fo_ + (size_t) call.at * (size_t) ed, fo_,
                                       (size_t) call.m * (size_t) ed * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
                       "primo cached store fo");
                }
            }
            stats_.batch_cached += sub_rows;
            c_beg = c_end;
        }
        ck(cudaEventRecord((cudaEvent_t) ev_pp_st_[1], cs(st_)), "primo cached tab done");
        ran_cached_s2 = true;
    }

    const bool pre_r1_on = pre_stage_on && pre_pending_.m1 > 0;
    std::vector<int32_t> uncached_used;
    uncached_used.reserve((size_t) n_expert_);
    // On RAM-resident discrete GPUs (!pool_), bucket uncached experts by tile_class(uncached_count[e])
    // while preserving ascending expert ID within each bucket to eliminate wasted MMQ tile padding (+38-42% PP).
    // When disk/NVMe-bound (APU or RAM-budgeted pool_), preserve strict ascending expert ID order for sequential I/O!
    if (pre_stage_on) {
        // Round 0 (and Round 1 when pre_r1_on) are pre-staged in slot_buf[0..1] (pre_pending_.exps);
        // append any remaining routed uncached experts in ascending order.
        uncached_used.insert(uncached_used.end(), pre_pending_.exps.begin(), pre_pending_.exps.end());
        for (int e = 0; e < n_expert_; ++e)
            if (!pre_pending_.in_pre[(size_t) e] && uncached_count[(size_t) e] > 0) uncached_used.push_back(e);
    } else if (!shares_memory() && !pool_) {
        for (int cls = 0; cls < kClasses; ++cls)
            for (int e = 0; e < n_expert_; ++e)
                if (uncached_count[(size_t) e] > 0 && tile_class(uncached_count[(size_t) e]) == cls)
                    uncached_used.push_back(e);
    } else {
        for (int e = 0; e < n_expert_; ++e)
            if (uncached_count[(size_t) e] > 0) uncached_used.push_back(e);
    }

    const int n_used_uncached = (int) uncached_used.size();
    const int n_round = (n_used_uncached + per_round - 1) / per_round;

    // Wait only for Round 0 right now so Round 0 MMQ starts immediately while pre_stage_ finishes Round 1 in parallel!
    if (pre_launched) {
        const Clock::time_point tio = Clock::now();
        if (pre_r1_on && n_round > 1) {
            wait_primo_pre_stage_r0();
        } else {
            pre_launched = false;
            wait_primo_pre_stage();
        }
        if (prof_.on) prof_.primo_s2_io += ms_since(tio);
    }

    // Zero-I/O RAM pool warmup: assign free/evictable pool_ slots for the hottest uncached experts that will pass
    // through stage_to in rounds >= first_stage_rd, eliminating the multi-second pool_reseed() stall on decode token 1!
    std::vector<int32_t> pool_cap;
    const int first_stage_rd = pre_r1_on ? 2 : (pre_stage_on ? 1 : 0);
    if (pool_ && n >= 2048 && owns_experts((size_t) il) && n_round > first_stage_rd) {
        const size_t ne = (size_t) n_expert_;
        const size_t sz_c = pool_size_of_[(size_t) il];
        PoolSize& z = pool_sizes_[sz_c];
        const size_t layer_want = std::max<size_t>(1, z.prot_max / (size_t) std::max(1, n_owned_moe_));
        std::vector<std::pair<int32_t, int32_t>> hot;
        const int beg_i = first_stage_rd * per_round;
        for (int i = beg_i; i < n_used_uncached; ++i) {
            const int32_t e = uncached_used[(size_t) i];
            const size_t x = (size_t) il * ne + (size_t) e;
            if (pool_of_[x] < 0 && !kept_[x] && uncached_count[(size_t) e] > 0)
                hot.push_back({uncached_count[(size_t) e], e});
        }
        if (!hot.empty()) {
            const size_t take = std::min(hot.size(), layer_want);
            std::partial_sort(hot.begin(), hot.begin() + (ptrdiff_t) take, hot.end(), std::greater<>());
            pool_cap.assign(ne, -1);
            size_t placed = 0;
            for (size_t k = 0; k < take; ++k) {
                const int32_t e = hot[k].second;
                const size_t v = pool_victim(il);
                if (v == SIZE_MAX) break;
                if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
                const size_t x = (size_t) il * ne + (size_t) e;
                pool_who_[v] = (int64_t) x;
                pool_of_[x] = (int32_t) v;
                pool_prot_[v] = 1;
                ++z.nprot;
                // Mark slot not-ready (2) until stage_to() finishes copying bytes, and protect it from being
                // re-evicted by pool_victim() within this prefill via pool_tick_ = pool_now_ & pool_ref_ = 1.
                pool_state_[v].store(2, std::memory_order_release);
                pool_tick_[v] = pool_now_;
                pool_ref_[v] = 1;
                pool_cap[(size_t) e] = (int32_t) v;
                ++placed;
            }
            if (placed == 0) pool_cap.clear();
        }
    }
    struct PoolCapGuard {
        Engine* eng;
        int il;
        std::vector<int32_t>& cap;
        ~PoolCapGuard() {
            if (!eng || cap.empty()) return;
            const size_t ne = (size_t) eng->n_expert_;
            PoolSize& z = eng->pool_sizes_[eng->pool_size_of_[(size_t) il]];
            for (size_t e = 0; e < cap.size(); ++e) {
                const int32_t vi = cap[e];
                if (vi < 0) continue;
                const size_t v = (size_t) vi;
                if (eng->pool_state_[v].load(std::memory_order_acquire) != 0) {
                    const size_t x = (size_t) il * ne + e;
                    if (eng->pool_of_[x] == vi) eng->pool_of_[x] = -1;
                    if (eng->pool_who_[v] == (int64_t) x) eng->pool_who_[v] = -1;
                    if (eng->pool_prot_[v]) {
                        eng->pool_prot_[v] = 0;
                        if (z.nprot > 0) --z.nprot;
                    }
                    eng->pool_tick_[v] = eng->pool_ref_[v] = 0;
                }
            }
        }
    } pool_cap_guard{this, il, pool_cap};
    const int32_t* pool_cap_ptr = pool_cap.empty() ? nullptr : pool_cap.data();

    if (n_round > 0) {
        init_dev_all();

        if (!pre_stage_on) {
            const int m0 = std::min(per_round, n_used_uncached);
            ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "primo stage");
            stage_to(slot_buf[0], L, uncached_used.data(), m0, up_, false, pool_cap_ptr);
            ck(cudaEventRecord((cudaEvent_t) ev_pp_up_[0], cs(up_)), "primo stage");
        }

        std::vector<int32_t> local_cnt, local_first;
        for (int rd = 0; rd < n_round; ++rd) {
            if (rd == 1 && pre_launched) {
                const Clock::time_point tio = Clock::now();
                pre_launched = false;
                wait_primo_pre_stage();
                if (prof_.on) prof_.primo_s2_io += ms_since(tio);
            }
            const int s = pp ? (rd & 1) : 0;
            uint8_t* const sbuf = slot_buf[s];
            const int e_beg = rd * per_round;
            const int rm = std::min(per_round, n_used_uncached - e_beg);
            const int32_t* rd_exps = uncached_used.data() + e_beg;
            const size_t down_at = pad((size_t) rm * step);

            if ((pp && (rd >= 2 || (ran_cached_s2 && rd == 1))) || (!pp && rd >= 1))
                ck(cudaEventSynchronize((cudaEvent_t) ev_pp_st_[s]), "primo tab sync");

            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_pp_up_[s], 0), "primo wait stage");

            std::fill(slot_rank.begin(), slot_rank.end(), -1);
            for (int j = 0; j < rm; ++j) slot_rank[(size_t) rd_exps[j]] = j;

            int32_t* tab_cur = h_pm_tab_[s];
            local_cnt.resize((size_t) rm);
            local_first.resize((size_t) rm);
            const int cap_rows = rows_ * n_used_;

            for (int c_beg = 0; c_beg < n_calls;) {
                int c_end = c_beg, sub_tok = 0, sub_rows = 0;
                std::fill(local_cnt.begin(), local_cnt.end(), 0);
                while (c_end < n_calls) {
                    const Call& call = calls_[(size_t) c_end];
                    const int m = call.m, rr = m * n_used_;
                    const int32_t* call_ids = all_ids + (size_t) call.at * (size_t) n_used_;
                    const uint8_t* const cc_row = defer_cached ? nullptr : (call_cached.data() + (size_t) c_end * (size_t) n_expert_);
                    int add_rows = 0;
                    for (int i = 0; i < rr; ++i) {
                        const size_t e = (size_t) call_ids[i];
                        const bool is_c = defer_cached ? (L.slot[e] != nullptr) : (cc_row[e] != 0);
                        if (!is_c && slot_rank[e] >= 0) ++add_rows;
                    }
                    if (c_end > c_beg) {
                        if (L.f32rows && !bf16_x_) break;
                        if (sub_tok + m > cap_rows || sub_rows + add_rows > cap_rows) break;
                    }
                    for (int i = 0; i < rr; ++i) {
                        const size_t e = (size_t) call_ids[i];
                        const bool is_c = defer_cached ? (L.slot[e] != nullptr) : (cc_row[e] != 0);
                        if (!is_c) {
                            const int j = slot_rank[e];
                            if (j >= 0) ++local_cnt[(size_t) j];
                        }
                    }
                    sub_tok += m;
                    sub_rows += add_rows;
                    ++c_end;
                    if (L.f32rows && !bf16_x_) break;
                }
                if (sub_rows == 0) {
                    c_beg = c_end;
                    continue;
                }

                const int tok_beg = calls_[(size_t) c_beg].at;
                const bool use_cls = !L.f32rows && !situ_on_;
                const size_t n_b_cls = use_cls ? (size_t) kClasses : 1;
                const size_t b_ints = n_b_cls * (size_t) (rm + 1);
                int32_t* h_tok = tab_cur;
                int32_t* h_bounds = h_tok + sub_rows;
                int32_t* h_tok_off = h_bounds + b_ints;
                int32_t* h_row_idx = h_tok_off + (sub_tok + 1);
                float* h_row_w = (float*) (h_row_idx + sub_rows);
                const size_t slice_ints = (size_t) 3 * (size_t) sub_rows + b_ints + (size_t) (sub_tok + 1);
                tab_cur += slice_ints;

                int at = 0, most = 0;
                int cls_most[kClasses] = {};
                if (use_cls) {
                    for (int cls = 0; cls < kClasses; ++cls) {
                        int32_t* b = h_bounds + (size_t) cls * (size_t) (rm + 1);
                        for (int j = 0; j < rm; ++j) {
                            b[j] = at;
                            const int rc_j = local_cnt[(size_t) j];
                            if (rc_j > 0 && tile_class(rc_j) == cls) {
                                local_first[(size_t) j] = at;
                                cls_most[cls] = std::max(cls_most[cls], rc_j);
                                at += rc_j;
                            }
                        }
                        b[rm] = at;
                    }
                } else {
                    for (int j = 0; j < rm; ++j) {
                        h_bounds[j] = at;
                        local_first[(size_t) j] = at;
                        most = std::max(most, local_cnt[(size_t) j]);
                        at += local_cnt[(size_t) j];
                    }
                    h_bounds[rm] = at;
                }

                int csr_at = 0;
                for (int c = c_beg; c < c_end; ++c) {
                    const Call& call = calls_[(size_t) c];
                    const uint8_t* const cc_row = defer_cached ? nullptr : (call_cached.data() + (size_t) c * (size_t) n_expert_);
                    for (int lt = 0; lt < call.m; ++lt) {
                        const int t = (call.at - tok_beg) + lt;
                        h_tok_off[t] = csr_at;
                        const int32_t* tid = all_ids + (size_t) (call.at + lt) * (size_t) n_used_;
                        const float* tw = all_w + (size_t) (call.at + lt) * (size_t) n_used_;
                        for (int k = 0; k < n_used_; ++k) {
                            const size_t e = (size_t) tid[k];
                            const bool is_c = defer_cached ? (L.slot[e] != nullptr) : (cc_row[e] != 0);
                            if (is_c) continue;
                            const int j = slot_rank[e];
                            if (j < 0) continue;
                            const int row = local_first[(size_t) j]++;
                            h_tok[row] = t;
                            h_row_idx[csr_at] = row;
                            h_row_w[csr_at] = tw[k];
                            ++csr_at;
                        }
                    }
                }
                h_tok_off[sub_tok] = csr_at;

                ck(cudaMemcpyAsync(tab_, h_tok, slice_ints * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
                   "primo round tab");

                const int32_t* d_tok = tab_;
                const int32_t* d_bounds = d_tok + sub_rows;
                const int32_t* d_tok_off = d_bounds + b_ints;
                const int32_t* d_row_idx = d_tok_off + (sub_tok + 1);
                const float* d_row_w = (const float*) (d_row_idx + sub_rows);

                if (L.f32rows) {
                    if (bf16_x_) {
                        // Coalesced BF16 path: gather+convert directly to bf16_x_ so dx_ is free for down GEMM output.
                        const float* x_src = r_has_xn ? (dev_xn_all + (size_t) tok_beg * (size_t) n_embd_) : dx_;
                        if (!r_has_xn)
                            ck(cudaMemcpyAsync(dx_, h_pm_xn_ + (size_t) tok_beg * (size_t) n_embd_,
                                               (size_t) sub_tok * (size_t) n_embd_ * sizeof(float), cudaMemcpyHostToDevice,
                                               cs(st_)),
                               "primo load xn");
                        gather_rows_bf16(x_src, d_tok, bf16_x_, n_embd_, sub_rows, st_);
                    } else {
                        const float* x_src = r_has_xn ? (dev_xn_all + (size_t) tok_beg * (size_t) n_embd_) : xn_;
                        if (!r_has_xn)
                            ck(cudaMemcpyAsync(xn_, h_pm_xn_ + (size_t) tok_beg * (size_t) n_embd_,
                                               (size_t) sub_tok * (size_t) n_embd_ * sizeof(float), cudaMemcpyHostToDevice,
                                               cs(st_)),
                               "primo load xn");
                        gather_rows(x_src, d_tok, dx_, n_embd_, sub_rows, st_);
                        round_bf16(dx_, (size_t) sub_rows * (size_t) n_embd_, st_);
                    }
                    for (int j = 0; j < rm; ++j) {
                        const int rows_j = local_cnt[(size_t) j], at_j = h_bounds[j];
                        if (rows_j == 0) continue;
                        const uint16_t* sl = (const uint16_t*) (sbuf + (size_t) j * step);
                        if (bf16_x_) {
                            gemm_bf16(blas_, sl, bf16_x_ + (size_t) at_j * (size_t) n_embd_,
                                      gu_ + (size_t) at_j * (size_t) ff2, n_embd_, (int) gu_rows, (int) gu_rows, rows_j);
                        } else {
                            primo::bf16_to_f32_vec(sl, wf_, (size_t) gu_rows * (size_t) n_embd_, st_);
                            gemm_f32(blas_, wf_, dx_ + (size_t) at_j * (size_t) n_embd_,
                                     gu_ + (size_t) at_j * (size_t) ff2, n_embd_, (int) gu_rows, (int) gu_rows, rows_j);
                        }
                    }
                } else {
                    const float* x_src = r_has_xn ? (dev_xn_all + (size_t) tok_beg * (size_t) ed) : dx_;
                    if (!r_has_xn)
                        ck(cudaMemcpyAsync(dx_, h_pm_xn_ + (size_t) tok_beg * (size_t) ed,
                                           (size_t) sub_tok * (size_t) ed * sizeof(float), cudaMemcpyHostToDevice,
                                           cs(st_)),
                           "primo load xn");
                    const bool share_mqu = L.mixed() && Mmq::q8_layout(ut) == Mmq::q8_layout(gt);
                    void* const mqu_ptr = share_mqu ? mq_ : mqu_;
                    Mmq::quantize(x_src, d_tok, mq_, gt, ed, ed, sub_rows, st_);
                    if (L.mixed() && !share_mqu) Mmq::quantize(x_src, d_tok, mqu_, ut, ed, ed, sub_rows, st_);
                    if (use_cls) {
                        for (int cls = 0; cls < kClasses; ++cls) {
                            if (cls_most[cls] == 0) continue;
                            const int32_t* b = d_bounds + (size_t) cls * (size_t) (rm + 1);
                            mmq_->mul(sbuf, gt, gu_rows, ed, step, rm, mq_, b, iota_, sub_rows, cls_most[cls], gu_, ff2,
                                      st_);
                            if (L.mixed())
                                mmq_->mul(sbuf + L.gu_bytes, ut, ff, ed, step, rm, mqu_ptr, b, iota_, sub_rows,
                                          cls_most[cls], gu_ + ff, ff2, st_);
                        }
                    } else {
                        mmq_->mul(sbuf, gt, gu_rows, ed, step, rm, mq_, d_bounds, iota_, sub_rows, most, gu_, ff2,
                                  st_);
                        if (L.mixed())
                            mmq_->mul(sbuf + L.gu_bytes, ut, ff, ed, step, rm, mqu_ptr, d_bounds, iota_, sub_rows, most,
                                      gu_ + ff, ff2, st_);
                    }
                }

                bool fused = false;
                if (!L.f32rows && !guard) {
                    if (L.no_gate) {
                        fused = Mmq::quantize_relu_sqr(gu_, mq2_, dt, ff, sub_rows, relu_sqr_clamp_, st_);
                    } else if (situ_on_) {
                        Mmq::SituGroups sg{};
                        for (int j = 0; j < rm; ++j) {
                            if (local_cnt[(size_t) j] == 0) continue;
                            if (sg.n >= ink::kSituGroups)
                                throw std::logic_error("primo_round_major_layer: more staged experts than SITU's groups");
                            sg.start[sg.n] = h_bounds[j];
                            sg.scale[sg.n] = L.gu_scale.empty() ? 1.f : L.gu_scale[(size_t) rd_exps[j]];
                            ++sg.n;
                        }
                        sg.start[sg.n] = sub_rows;
                        fused = Mmq::quantize_situ(gu_, mq2_, dt, ff, sub_rows, sg, situ_.beta, situ_.linear_beta, st_);
                    } else if (gelu_) {
                        fused = Mmq::quantize_geglu(gu_, mq2_, dt, ff, sub_rows, st_);
                    } else {
                        fused = Mmq::quantize_swiglu(gu_, mq2_, dt, ff, sub_rows, limit, st_);
                    }
                }
                if (!fused) {
                    if (L.no_gate) {
                        relu_sqr_clamp(gu_, hx_, (int64_t) sub_rows * n_ff_exp_, relu_sqr_clamp_, st_);
                    } else if (situ_on_) {
                        ink::SituGroups sg{};
                        for (int j = 0; j < rm; ++j) {
                            if (local_cnt[(size_t) j] == 0) continue;
                            if (sg.n >= ink::kSituGroups)
                                throw std::logic_error("primo_round_major_layer: more staged experts than SITU's groups");
                            sg.start[sg.n] = h_bounds[j];
                            sg.scale[sg.n] = L.gu_scale.empty() ? 1.f : L.gu_scale[(size_t) rd_exps[j]];
                            ++sg.n;
                        }
                        sg.start[sg.n] = sub_rows;
                        ink::situ_rows(gu_, hx_, n_ff_exp_, sub_rows, sg, situ_.beta, situ_.linear_beta, st_);
                    } else if (gelu_) {
                        geglu_rows(gu_, hx_, n_ff_exp_, sub_rows, st_);
                    } else {
                        swiglu_clamp_rows(gu_, hx_, n_ff_exp_, sub_rows, limit, st_);
                    }
                    if (guard) guard_half_sums(hx_, ff, n_ff_exp_, sub_rows, hf_, st_);
                }

                if (L.f32rows) {
                    if (bf16_x_) f32_to_bf16(hx_, bf16_x_, (size_t) sub_rows * (size_t) ff, st_);
                    else round_bf16(hx_, (size_t) sub_rows * (size_t) ff, st_);
                    for (int j = 0; j < rm; ++j) {
                        const int rows_j = local_cnt[(size_t) j], at_j = h_bounds[j];
                        if (rows_j == 0) continue;
                        const uint16_t* sl = (const uint16_t*) (sbuf + down_at + (size_t) j * L.d_bytes);
                        if (bf16_x_) {
                            gemm_bf16(blas_, sl, bf16_x_ + (size_t) at_j * (size_t) ff,
                                      dx_ + (size_t) at_j * (size_t) ed, (int) ff, ed, ed, rows_j);
                        } else {
                            primo::bf16_to_f32_vec(sl, wf_, (size_t) ed * (size_t) ff, st_);
                            gemm_f32(blas_, wf_, hx_ + (size_t) at_j * (size_t) ff,
                                     dx_ + (size_t) at_j * (size_t) ed, (int) ff, ed, ed, rows_j);
                        }
                    }
                } else {
                    if (!fused) Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, sub_rows, st_);
                    if (use_cls) {
                        for (int cls = 0; cls < kClasses; ++cls) {
                            if (cls_most[cls] == 0) continue;
                            const int32_t* b = d_bounds + (size_t) cls * (size_t) (rm + 1);
                            mmq_->mul(sbuf + down_at, dt, ed, ff, L.d_bytes, rm, mq2_, b, iota_, sub_rows,
                                      cls_most[cls], dx_, ed, st_);
                        }
                    } else {
                        mmq_->mul(sbuf + down_at, dt, ed, ff, L.d_bytes, rm, mq2_, d_bounds, iota_, sub_rows, most,
                                  dx_, ed, st_);
                    }
                    if (guard) scale_rows(dx_, ed, ed, sub_rows, iota_, hf_, false, st_);
                }

                if (r_has_fo) {
                    primo::moe_round_accum(dx_, d_tok_off, d_row_idx, d_row_w,
                                           dev_fo_all + (size_t) tok_beg * (size_t) ed, ed, sub_tok, st_);
                } else {
                    for (int c = c_beg; c < c_end; ++c) {
                        const Call& call = calls_[(size_t) c];
                        const int t_off = call.at - tok_beg;
                        if (h_tok_off[t_off] == h_tok_off[t_off + call.m]) continue;
                        ck(cudaMemcpyAsync(fo_, h_pm_fo_ + (size_t) call.at * (size_t) ed,
                                           (size_t) call.m * (size_t) ed * sizeof(float), cudaMemcpyHostToDevice,
                                           cs(st_)),
                           "primo load fo");
                        primo::moe_round_accum(dx_, d_tok_off + t_off, d_row_idx, d_row_w, fo_, ed, call.m, st_);
                        ck(cudaMemcpyAsync(h_pm_fo_ + (size_t) call.at * (size_t) ed, fo_,
                                           (size_t) call.m * (size_t) ed * sizeof(float), cudaMemcpyDeviceToHost,
                                           cs(st_)),
                           "primo store fo");
                    }
                }
                stats_.batch_staged += sub_rows;
                c_beg = c_end;
            }
            ck(cudaEventRecord((cudaEvent_t) ev_pp_st_[s], cs(st_)), "primo round done");

            if (rd + 1 < n_round && !(rd == 0 && pre_r1_on)) {
                const Clock::time_point tio = Clock::now();
                const int ns = pp ? ((rd + 1) & 1) : 0;
                const int next_beg = (rd + 1) * per_round;
                const int next_m = std::min(per_round, n_used_uncached - next_beg);
                if (!pp || rd + 1 >= 2)
                    ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_pp_st_[ns], 0), "primo wait slot");
                stage_to(slot_buf[ns], L, uncached_used.data() + next_beg, next_m, up_, false, pool_cap_ptr);
                ck(cudaEventRecord((cudaEvent_t) ev_pp_up_[ns], cs(up_)), "primo next stage");
                if (prof_.on) prof_.primo_s2_io += ms_since(tio);
            }
        }
        if (pre_launched) {
            pre_launched = false;
            wait_primo_pre_stage();
        }
        if (r_has_fo)
            ck(cudaMemcpyAsync(h_pm_fo_, dev_fo_all, all_e_bytes, cudaMemcpyDeviceToHost, cs(st_)),
               "primo store fo all");
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "primo free");
        // Launch next MoE layer's Round 0 pre-stage BEFORE cudaStreamSynchronize(st_)!
        // When pp && n_round == 2, slot_buf[0] is already free at ev_pp_st_[0] (end of Round 0 MMQ),
        // so next layer's NVMe read overlaps 100% with this layer's Round 1 MMQ + fo D2H!
        void* next_wait0 = (pp && n_round == 2) ? ev_pp_st_[0] : ev_free_;
        void* next_wait1 = (pp && n_round == 2) ? ev_pp_st_[1] : nullptr;
        for (int next_il = il_at + 1; next_il < hi_; ++next_il) {
            if (layers_[(size_t) next_il].moe) {
                launch_primo_pre_stage(next_il, n, host, next_wait0, next_wait1);
                break;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "primo stage 2");
    } else if (ran_cached_s2) {
        if (r_has_fo)
            ck(cudaMemcpyAsync(h_pm_fo_, dev_fo_all, all_e_bytes, cudaMemcpyDeviceToHost, cs(st_)),
               "primo store fo all");
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "primo free");
        for (int next_il = il_at + 1; next_il < hi_; ++next_il) {
            if (layers_[(size_t) next_il].moe) {
                launch_primo_pre_stage(next_il, n, host);
                break;
            }
        }
        ck(cudaStreamSynchronize(cs(st_)), "primo stage 2");
    }
    if (prof_.on) prof_.primo_s2 += ms_since(t_ps2);

    // Cross-layer pre-stage fallback if neither branch above launched it
    if (!pre_pending_.active) {
        for (int next_il = il_at + 1; next_il < hi_; ++next_il) {
            if (layers_[(size_t) next_il].moe) {
                launch_primo_pre_stage(next_il, n, host);
                break;
            }
        }
    }

    // ---- Stage 3: defer layer_tail into next layer's per-call H2D loop when safe (eliminates 32+ GB of r_ PCIe!) ----
    bool any_mark = false;
    if (!save_layer_after_head()) {
        for (const Call& call : calls_)
            if (call.mark >= 0 && marks[call.mark].state) { any_mark = true; break; }
    }
    static const bool env_defer_tail = [] {
        const char* v = std::getenv("STRATA_PRIMO_DEFER_TAIL");
        return !v || v[0] != '0';
    }();
    if (env_defer_tail && host && !last_turn && !any_mark && carry.width == 0 && il_at + 1 < hi_) {
        pending_tail_il = il_at;
        fetch(0);
        if (n_calls > 1) fetch(1);
        staged_il_ = -1;
        return true;
    }

    // Fallback Stage 3 (last_turn, marks, or tail_carry): full-duplex PCIe overlap: rs_ H2D + st_ tail + up_ D2H
    const Clock::time_point t_ps3 = Clock::now();
    const bool save_s3 = host && (!last_turn || next_);
    if (host) {
        fetch(0);
        if (n_calls > 1) fetch(1);
    }
    for (int c = 0; c < n_calls; ++c) {
        const Call& call = calls_[(size_t) c];
        const int m = call.m;
        r_ = half(c);
        pos_ = pos0 + call.at;
        tok_ = tokens + call.at;
        if (host) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_in_[c % 2], 0), "primo tail wait r");
        ck(cudaMemcpyAsync(fo_, h_pm_fo_ + (size_t) call.at * (size_t) ed,
                           (size_t) m * (size_t) ed * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "primo tail fo");
        if (carry.dev && carry.width > 0)
            ck(cudaMemcpyAsync(carry.dev, h_pm_carry_ + (size_t) call.at * (size_t) carry.width,
                               (size_t) m * (size_t) carry.width * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
               "primo tail carry");
        layer_tail(L_at, il_at, m);
        if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
            ck(cudaStreamSynchronize(cs(st_)), "read");
            const int64_t pos = pos_ + m;
            save_layer(il_at, pos, state);
            if (last_turn) {
                for (int j = n_layer_; j < (int) layers_.size(); ++j) save_layer(j, pos, state);
                save_last(pos, state);
            }
        }
        if (save_s3) {
            ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "primo tail done");
            ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_out_[c % 2], 0), "primo tail d2h wait");
            ck(cudaMemcpyAsync(home(c), r_, (size_t) m * r_bytes, cudaMemcpyDeviceToHost, cs(up_)), "primo tail out");
            ck(cudaEventRecord((cudaEvent_t) ev_pp_st_[c % 2], cs(up_)), "primo tail d2h done");
            if (c + 2 < n_calls) {
                ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_pp_st_[c % 2], 0), "primo tail h2d wait");
                fetch(c + 2);
            }
        } else if (host && c + 2 < n_calls) {
            ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "primo tail done");
            ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[c % 2], 0), "primo tail h2d wait");
            fetch(c + 2);
        }
    }
    if (save_s3) ck(cudaStreamSynchronize(cs(up_)), "primo stage 3 d2h");
    ck(cudaStreamSynchronize(cs(st_)), "primo stage 3");
    if (prof_.on) prof_.primo_s3 += ms_since(t_ps3);
    if (host && !last_turn) {
        fetch(0);
        if (n_calls > 1) fetch(1);
    }
    staged_il_ = -1;
    return true;
}

// A prompt's tokens in the calls eval() would get, max_rows() at a time.  With experts outside the cache, each
// call copies every layer's through the staging buffer, which is most of what reading a prompt takes.  So the
// calls go through a layer one after the other before any goes on to the next, and the second one finds the
// layer's experts where the first one's copy left them (moe_rows()).  A call's tokens meet what they met in a
// call of their own, in the same order, so the result is eval()'s.  But a call under stage_ahead tokens takes
// those experts too, which on its own it would not, and its sums are split as a larger call's.  A read of fewer
// than stage_ahead tokens is the calls themselves: the copy of every layer's experts took a second, where its
// calls copy the experts they route to.
//
// All a call needs kept from one layer to the next is its rows of the residual.  r_ holds two calls' rows.  With
// more calls, a call's rows go to host memory when the card is done with them and come back before the call's
// turn at the next layer, in the half of r_ the call two before it has left: both copies are on a stream of
// their own, beside the card's work on the call between.
//
// A checkpoint inside the read (a mark) is taken a layer at a time: when a layer has run the tokens before it,
// the layer's state is what save_state() would find there, and it is copied before the next call changes it.
bool Engine::read(const int32_t* tokens, int n, const Mark* marks, int n_marks,
                  const std::function<bool(int, int)>* turn) {
    if (n < 1 || n > read_rows_) throw std::logic_error("read takes 1 to max_read() tokens");
    static const bool env_prof = [] { const char* v = std::getenv("STRATA_POLY_PROFILE"); return v && v[0] != '0'; }();
    prof_.on = env_prof && n >= 16;
    prof_.reset();
    const Clock::time_point t_read_start = Clock::now();
    const auto print_prof = [&] {
        if (!prof_.on) return;
        const double tot = ms_since(t_read_start);
        std::fprintf(stderr,
                     "poly-prof n=%d calls=%d total=%.1fms | ctrl=%.1f proj=%.1f conv=%.1f attn=%.1f out=%.1f "
                     "ffn_in=%.1f | route=%.1f moe_c=%.1f stage=%.1f moe_s=%.1f sum=%.1f | tail=%.1f res=%.1f "
                     "draft=%.1f | primo(%d): s1=%.1f s2=%.1f(io=%.1f) s3=%.1f\n",
                     n, (int) calls_.size(), tot, prof_.ctrl, prof_.proj, prof_.conv, prof_.attn, prof_.out,
                     prof_.ffn_in, prof_.route, prof_.moe_cached, prof_.moe_stage, prof_.moe_staged, prof_.moe_sum,
                     prof_.tail, prof_.res_copy, prof_.draft, prof_.primo_layers, prof_.primo_s1, prof_.primo_s2,
                     prof_.primo_s2_io, prof_.primo_s3);
        prof_.on = false;
    };
    for (const Image& im : images_)
        if (im.at < pos_ + n && im.at + im.n > pos_)
            throw std::logic_error("read takes no rows of a picture: eval() does, a picture a call");
    for (int k = 0; k < n_marks; ++k)
        if (marks[k].at <= (k ? marks[k - 1].at : 0) || marks[k].at >= n)
            throw std::logic_error("read: the marks rise, above 0 and below the tokens read");

    // the calls: up to max_rows() tokens each, and none across a mark
    calls_.clear();
    for (int at = 0, k = 0; at < n;) {
        const int m = std::min(rows_, (k < n_marks ? marks[k].at : n) - at);
        const bool ends = k < n_marks && at + m == marks[k].at;
        calls_.push_back({at, m, ends ? k : -1});
        at += m;
        k += ends;
    }
    const int n_calls = (int) calls_.size();
    MapPause map_pause(*this);
    OnCard here(device_, split_);
    cover(pos_ + n);
    // On several cards, each reads through its own layers and hands the rows on, and `turn` hears of a card's
    // turns as its share of the model's layers: [lo_, to).
    const std::function<bool(int, int)>* asked = turn;
    std::function<bool(int, int)> share;
    const auto share_to = [&](int to) {
        if (!asked || (lo_ == 0 && to == n_layer_)) return asked;   // all of them
        share = [&, to](int done, int of) { return (*asked)(lo_ * of + done * (to - lo_), n_layer_ * of); };
        return (const std::function<bool(int, int)>*) &share;
    };
    const int min_read = opt_.stage_ahead > 0 ? std::min(opt_.stage_ahead, 2 * rows_) : 0;
    if (n_calls == 1 || n < min_read || !mmq_ || all_cached()) {
        turn = share_to(n_layer_);   // eval() takes the calls through the cards after this one
        // On several cards the next one takes a call on a thread of its own, while this one runs the call after
        // it.  Each card runs the calls as eval() does, in the same order.
        Behind behind;
        for (int c = 0; c < n_calls; ++c) {
            const Call& call = calls_[(size_t) c];
            if (next_) {
                run(tokens + call.at, call.m);
                behind.wait();
                hand_on(pos_, call.m, pass_rows(call.m));
                behind.go([this, t = tokens + call.at, m = call.m] { next_->eval(t, m, false); });
                pos_ += call.m;
                stats_.tokens += call.m;
            } else {
                eval(tokens + call.at, call.m, false);
            }
            if (call.mark >= 0 && marks[call.mark].state) {
                behind.wait();
                save_state(marks[call.mark].state);
            }
            if (turn && c + 1 < n_calls && !(*turn)(c + 1, n_calls)) {
                behind.wait();
                return false;
            }
        }
        behind.wait();
        print_prof();
        return true;
    }
    widen_stage();
    turn = share_to(hi_);
    if (pos_ + n > opt_.max_context)
        throw std::runtime_error("the context is full (" + std::to_string(opt_.max_context) + " tokens)");

    ck(cudaStreamSynchronize(cs(st_)), "read");
    if (n_swap_ > 0) follow(0);
    const size_t e_row = (size_t) n_embd_, r_row = (size_t) streams() * e_row, r_bytes = r_row * sizeof(float);
    const size_t part = (size_t) std::max(streams(), draft_ ? 3 : 1) * rows_ * e_row;   // a call's rows of r_
    const float scale = embed_scale();
    float* const r0 = r_;
    const int64_t pos0 = pos_;
    const bool host = n_calls > 2 || (no_gate_ && n_calls >= 1);
    if (host && h_res_rows_ < n) {   // for this read's tokens and some more, so that a longer one seldom asks again
        hfree(h_res_);
        h_res_ = nullptr;
        h_res_rows_ = std::min(read_rows_, (n + 4095) / 4096 * 4096);
        h_res_ = (float*) hmalloc((size_t) h_res_rows_ * r_bytes, "pinned memory");
    }
    const auto home = [&](int c) { return h_res_ + (size_t) calls_[(size_t) c].at * r_row; };
    const auto half = [&](int c) { return r0 + (size_t) (host ? c % 2 : c) * part; };
    // call c's rows back into its half of r_, behind whatever the stream has there of the half's last call
    const auto fetch = [&](int c) {
        ck(cudaMemcpyAsync(half(c), home(c), (size_t) calls_[(size_t) c].m * r_bytes, cudaMemcpyHostToDevice,
                           cs(rs_)),
           "read");
        ck(cudaEventRecord((cudaEvent_t) ev_in_[c % 2], cs(rs_)), "read");
    };
    if (host && !pass_ && n_calls > 1) {
        workers_->run(n_calls, [&](int c) {
            const Call& call = calls_[(size_t) c];
            float* rows = home(c);
            for (int t = 0; t < call.m; ++t) {
                float* r = rows + (size_t) t * r_row;
                if (!input(tokens[call.at + t], pos0 + call.at + t, r) && scale != 1.f)
                    for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
                for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
            }
        });
    } else {
        for (int c = 0; c < n_calls; ++c) {
            const Call& call = calls_[(size_t) c];
            float* rows = host ? home(c) : h_r_;
            if (pass_)
                std::memcpy(rows, pass_ + (size_t) (pos0 + call.at - pass_at_) * r_row, (size_t) call.m * r_bytes);
            for (int t = 0; t < call.m && !pass_; ++t) {
                float* r = rows + (size_t) t * r_row;
                if (!input(tokens[call.at + t], pos0 + call.at + t, r) && scale != 1.f)
                    for (size_t i = 0; i < e_row; ++i) r[i] *= scale;
                for (int h = 1; h < streams(); ++h) std::memcpy(r + (size_t) h * e_row, r, e_row * sizeof(float));
            }
            if (host) continue;
            ck(cudaMemcpyAsync(half(c), h_r_, (size_t) call.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
            ck(cudaStreamSynchronize(cs(st_)), "embed");   // h_r_ is filled again
        }
    }
    if (host) {
        fetch(0);
        if (n_calls > 1) fetch(1);
    }
    // a turn for each layer, and one for the model's output, which the draft block keeps a row of
    const int turns = hi_ - lo_ + (draft_ ? 1 : 0);
    int pending_tail_il = -1;
    shared_ahead_ = true;
    struct ReadPreGuard {
        Engine* eng;
        ~ReadPreGuard() {
            if (eng) {
                try { eng->wait_primo_pre_stage(); } catch (...) {}
            }
        }
    } read_pre_guard{this};
    if (ev_free_) ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "read pre-stage init");
    if (pool_ && pool_now_ == 0) ++pool_now_;
    for (int m_il = lo_; m_il < hi_; ++m_il) {
        if (layers_[(size_t) m_il].moe) {
            launch_primo_pre_stage(m_il, n, host);
            break;
        }
    }
    try {
        for (int k = 0; k < turns; ++k) {
            const int il = lo_ + k;
            // Between two turns the caller may give the read up.  The layers so far have the read's tokens in
            // their state and the others have not: the sequence cannot go on from here, nor from where it was.
            if (turn && k > 0 && !(*turn)(k, turns)) {
                if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
                ck(cudaStreamSynchronize(cs(st_)), "read");
                shared_ahead_ = false;
                r_ = r0;
                pos_ = pos0;
                return false;
            }
            if (il < n_layer_ && primo_round_major_layer(il, tokens, n, pos0, marks, host, r0, part, r_row, r_bytes,
                                                         k == turns - 1, pending_tail_il)) {
                continue;
            }
            // If a pre-stage was in flight for this MoE layer and primo_round_major_layer declined it,
            // wait before layer() / moe_rows() touches stage_, h_stage_, or up_.
            if (pre_pending_.active && pre_pending_.il == il) wait_primo_pre_stage();
            // Hybrid call-major run: consecutive fully-cached layers keep r_ resident in VRAM across all layers of the
            // run (one H2D + one D2H per call instead of per layer), eliminating up to ~50 GB of PCIe residual copies.
            if (host && il < n_layer_ && layer_all_cached(il)) {
                int k1 = k;
                while (k1 < hi_ - lo_ && layer_all_cached(lo_ + k1)) ++k1;
                if (k1 - k >= 2) {
                    const bool last_run = (k1 == turns), out = last_run && next_;
                    for (int c = 0; c < n_calls; ++c) {
                        const Call& call = calls_[(size_t) c];
                        r_ = half(c);
                        pos_ = pos0 + call.at;
                        tok_ = tokens + call.at;
                        {
                            const double tr0 = prof_.on ? prof_sync(st_) : 0;
                            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_in_[c % 2], 0), "read");
                            if (prof_.on) prof_.res_copy += prof_sync(st_) - tr0;
                        }
                        if (pending_tail_il >= 0) {
                            const int ed = moe_dim();
                            ck(cudaMemcpyAsync(fo_, h_pm_fo_ + (size_t) call.at * (size_t) ed,
                                               (size_t) call.m * (size_t) ed * sizeof(float), cudaMemcpyHostToDevice,
                                               cs(st_)),
                               "deferred tail fo");
                            layer_tail(layers_[(size_t) pending_tail_il], pending_tail_il, call.m);
                        }
                        for (int j = k; j < k1; ++j) {
                            const int lj = lo_ + j;
                            layer(lj, call.m);
                            if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
                                ck(cudaStreamSynchronize(cs(st_)), "read");
                                const int64_t pos = pos_ + call.m;
                                save_layer(lj, pos, state);
                                if (j == turns - 1) {
                                    for (int s = n_layer_; s < (int) layers_.size(); ++s) save_layer(s, pos, state);
                                    save_last(pos, state);
                                }
                            }
                        }
                        if (!(last_run && c + 2 >= n_calls && !out)) {
                            ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "read");
                            ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[c % 2], 0), "read");
                            if (!last_run || out)
                                ck(cudaMemcpyAsync(home(c), half(c), (size_t) call.m * r_bytes, cudaMemcpyDeviceToHost,
                                                   cs(rs_)),
                                   "read");
                            if (c + 2 < n_calls) fetch(c + 2);
                        }
                        if (turn && c + 1 < n_calls && !(*turn)(k + (c + 1) * (k1 - k) / n_calls, turns)) {
                            ck(cudaStreamSynchronize(cs(rs_)), "read");
                            ck(cudaStreamSynchronize(cs(st_)), "read");
                            shared_ahead_ = false;
                            r_ = r0;
                            pos_ = pos0;
                            return false;
                        }
                    }
                    pending_tail_il = -1;
                    if (!last_run) {
                        fetch(0);
                        if (n_calls > 1) fetch(1);
                    }
                    k = k1 - 1;
                    continue;
                }
            }
            for (int c = 0; c < n_calls; ++c) {
                const Call& call = calls_[(size_t) c];
                r_ = half(c);
                pos_ = pos0 + call.at;
                tok_ = tokens + call.at;
                if (host) {
                    const double tr0 = prof_.on ? prof_sync(st_) : 0;
                    ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_in_[c % 2], 0), "read");
                    if (prof_.on) prof_.res_copy += prof_sync(st_) - tr0;
                }
                if (pending_tail_il >= 0) {
                    const int ed = moe_dim();
                    ck(cudaMemcpyAsync(fo_, h_pm_fo_ + (size_t) call.at * (size_t) ed,
                                       (size_t) call.m * (size_t) ed * sizeof(float), cudaMemcpyHostToDevice,
                                       cs(st_)),
                       "deferred tail fo");
                    layer_tail(layers_[(size_t) pending_tail_il], pending_tail_il, call.m);
                }
                if (il < n_layer_) {
                    layer(il, call.m);
                } else {
                    output_rows(0, call.m, hn_ + n_embd_);
                    draft_rows(tokens + call.at, ahead_pos_ == pos_ && tokens[call.at] == ahead_tok_ ? 1 : 0, call.m);
                    ++read_draft_calls_;
                }
                if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
                    ck(cudaStreamSynchronize(cs(st_)), "read");
                    const int64_t pos = pos_ + call.m;
                    if (il < n_layer_) save_layer(il, pos, state);
                    if (k == turns - 1) {   // what no turn is for: a layer behind the model's, the last output
                        for (int j = n_layer_; j < (int) layers_.size(); ++j) save_layer(j, pos, state);
                        save_last(pos, state);
                    }
                }
                // The card's work on the next call starts now.  This call's rows leave beside it, unless this was
                // the last turn, and the half is the next call's that uses it: the one two on, or the one with
                // this half at the next turn.  After the last turn the next card reads them.
                const bool last = k == turns - 1, out = last && next_;
                if (!host || (last && c + 2 >= n_calls && !out)) continue;
                ck(cudaEventRecord((cudaEvent_t) ev_out_[c % 2], cs(st_)), "read");
                ck(cudaStreamWaitEvent(cs(rs_), (cudaEvent_t) ev_out_[c % 2], 0), "read");
                if (!last || out)
                    ck(cudaMemcpyAsync(home(c), half(c), (size_t) call.m * r_bytes, cudaMemcpyDeviceToHost,
                                       cs(rs_)),
                       "read");
                if (!last || c + 2 < n_calls) fetch(c + 2 < n_calls ? c + 2 : c % 2);
            }
            pending_tail_il = -1;
        }
        if (host) ck(cudaStreamSynchronize(cs(rs_)), "read");
        if (next_ && !host) {   // the rows are in r_, a call's in each half
            float* h = pass_rows(n);
            for (int c = 0; c < n_calls; ++c)
                ck(cudaMemcpyAsync(h + (size_t) calls_[(size_t) c].at * r_row, half(c), calls_[(size_t) c].m * r_bytes,
                                   cudaMemcpyDeviceToHost, cs(st_)),
                   "the next card");
            ck(cudaStreamSynchronize(cs(st_)), "the next card");
        }
    } catch (...) {
        if (host) cudaStreamSynchronize(cs(rs_));
        shared_ahead_ = false;
        r_ = r0;
        pos_ = pos0;
        throw;
    }
    wait_primo_pre_stage();
    shared_ahead_ = false;
    r_ = r0;
    pos_ = pos0;
    if (next_) {
        next_->pass_ = host ? h_res_ : h_pass_;
        next_->pass_at_ = pos0;
        std::vector<Mark> on(marks, marks + n_marks);   // the next card's part of each state is after this one's
        for (Mark& m : on)
            if (m.state) m.state += card_state_bytes();
        if (!next_->read(tokens, n, on.data(), n_marks, asked)) return false;
    }
    pos_ = pos0 + n;
    stats_.tokens += n;
    print_prof();
    return true;
}

// The tokens of a window of t that leave the recurrent state as it is after them: each but the last when there
// is a place for each, else as many as there are places, the first token among them and the others spread over
// the window.
unsigned Engine::snap_tokens(int t) const {
    const int most = t - 1;
    if (most <= snap_places_) return (1u << most) - 1u;
    unsigned bits = 0;
    for (int i = 0; i < snap_places_; ++i) bits |= 1u << (i * most / snap_places_);
    return bits;
}

// The recurrent layers are the only ones a wrong guess would spoil: every other layer's row of a position is
// written again when the position gets its real token.  So they leave the state as it was after tokens of the
// window (snap_, snap_tokens()), and keep() puts back the one after the last token that was right.
void Engine::window(const int32_t* tokens, int t) {
    if (t < 1 || t > opt_.window) throw std::logic_error("a window takes 1 to max_window() tokens");
    MapPause map_pause(*this);
    OnCard here(device_, split_);
    end_read();
    // the two ways are a choice only with experts on the CPU; a call that records launches says nothing of them
    const bool timed = t > 1 && !mostly_card_ready();
    const bool recorded = std::exchange(recorded_, false);
    // Under a freeze the way is the measured times', not the request's: a frozen answer's sums are the ones its
    // first token's way gives, whichever way that was.
    if (timed && !freeze_experts_) halves_ = pick_way(t);
    const Clock::time_point t0 = Clock::now();
    windowed_ = true;
    snap_bits_ = snap_tokens(t);
    snap_at_ = snap_;
    try {
        run(tokens, t);
    } catch (...) {
        windowed_ = false;
        snap_bits_ = 0;
        recorded_ = recorded_ || recorded;
        throw;
    }
    windowed_ = false;
    snap_bits_ = 0;
    std::copy(tokens, tokens + t, win_tok_);
    if (next_) {   // a card's way is timed by its own layers
        hand_on(pos_, t, pass_rows(t));
        if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
        recorded_ = recorded_ || recorded;
        win_ = t;
        next_->window(tokens, t);
        return;
    }
    float* h = draft_ ? hn_ + n_embd_ : xn_;
    const auto wtail_work = [&] {
        output_rows(0, t, h);
        lin(output_, h, wlogits_, t);
        finish_logits(wlogits_, t);
        ck(cudaMemcpyAsync(h_wlogits_, wlogits_, (size_t) t * n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "logits");
    };
    if (opt_.graphs && !opt_.dump) {
        void*& g = wtail_[t];
        if (!g) g = record(wtail_work);
        ck(cudaGraphLaunch((cudaGraphExec_t) g, cs(st_)), "window logits graph");
    } else {
        wtail_work();
    }
    ck(cudaStreamSynchronize(cs(st_)), "window");
    if (timed && !recorded_ && !freeze_experts_) took_way(t, ms_since(t0));
    recorded_ = recorded_ || recorded;
    win_ = t;
}

// How a window of t tokens goes through the layers: in halves, or its tokens together.  Each way is timed a few
// times, then the one that took less is taken.  The other still gets a window now and then: what each takes
// moves with the experts the cache holds and with what else the machine is doing.
bool Engine::pick_way(int t) {
    static const int env_halves = [] {
        const char* v = std::getenv("STRATA_NO_HALVES");
        if (!v || !*v) return -1;
        return v[0] != '0' ? 0 : 1;
    }();
    if (env_halves == 0 || (no_gate_ && env_halves < 0)) return false;
    const Way& whole = way_[0][t];
    const Way& split = way_[1][t];
    if (split.n < kWayFirst || whole.n < kWayFirst) return split.n < whole.n;   // in turn, the whole way first
    const bool halves = split.ms < whole.ms;
    if (++way_calls_[t] < std::min(kWayAgain << way_backoff_[t], kWayAgainMost)) return halves;
    way_calls_[t] = 0;
    if ((kWayAgain << way_backoff_[t]) < kWayAgainMost) ++way_backoff_[t];
    return !halves;
}

void Engine::took_way(int t, double ms) {
    Way& w = way_[halves_ ? 1 : 0][t];
    const Way& other = way_[halves_ ? 0 : 1][t];
    const bool behind = other.n >= kWayFirst && w.ms > other.ms;
    w.ms = w.n < kWayFirst ? (w.ms * w.n + ms) / (w.n + 1) : w.ms + (behind ? kWayBehind : kWayWeight) * (ms - w.ms);
    ++w.n;
    if (behind && w.ms < other.ms) way_calls_[t] = way_backoff_[t] = 0;   // the other way is behind now
}

void Engine::keep(int n) {
    if (n < 1 || n > win_) throw std::logic_error("keep takes 1 to the window's tokens");
    OnCard here(device_, split_);
    // The next card reads the window's rows again for the tokens it puts through its layers again: a right token's
    // row is the same, whatever came after it.
    if (n < win_) {
        // The state after the last right token, when that token left it.  Else the one of the last token before
        // it that did, and the right tokens after that one go through the layers again: they come out as they
        // did, and the state with them.
        const unsigned left = snap_tokens(win_) & ((1u << n) - 1u);   // the right tokens that left their state
        const int from = (int) std::bit_width(left);                  // the tokens the state at hand is after
        ck(cudaMemcpyAsync(state_, snap_ + size_t(std::popcount(left) - 1) * rec_n_, rec_n_ * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "keep");
        if (from < n) {
            pos_ += from;
            try {
                run(win_tok_ + from, n - from);
            } catch (...) {
                pos_ -= from;
                throw;
            }
            pos_ -= from;
        }
    }
    if (draft_) draft_rows(win_tok_, ahead_pos_ == pos_ && win_tok_[0] == ahead_tok_ ? 1 : 0, n);
    if (next_) next_->keep(n);
    pos_ += n;
    stats_.tokens += n;
    win_ = 0;
}

// The draft block's input for n tokens: each token's embedding and the model's output for the token before it
// (h, a row a token), each normed, the two side by side through the block's projection.  Returns the block's
// residual, and leaves its normed attention input in xn_ and xq_.  r_ is free between the model's calls, and the
// block works in it: n rows of the two halves, then the residual.
//
// h_r_ is written once the card has read the last copy out of it (ev_hr_): read()'s draft turn calls this for one
// call after another without waiting for the card in between.
float* Engine::draft_input(const int32_t* tokens, int64_t row, const float* h, int n) {
    const size_t e = (size_t) n_embd_, rows = (size_t) n;
    // read()'s draft turn calls this for one call after another without waiting for the card: the copy of the call
    // before may still be reading h_r_, so the host waits for it before writing the next call's rows
    if (!ev_hr_) {
        cudaEvent_t ev = nullptr;
        ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
        ev_hr_ = ev;
    } else {
        ck(cudaEventSynchronize((cudaEvent_t) ev_hr_), "embed");
    }
    for (int t = 0; t < n; ++t) input(tokens[t], row + t, h_r_ + (size_t) t * e);
    if (n < kStageRows) copy2(h_r_, cur_, n * n_embd_, nullptr, nullptr, 0, st_);
    else ck(cudaMemcpyAsync(cur_, h_r_, rows * e * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "embed");
    ck(cudaEventRecord((cudaEvent_t) ev_hr_, cs(st_)), "embed");
    rms_norm(cur_, fp(d_enorm_), r_, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    rms_norm(h, fp(d_hnorm_), r_ + e, n_embd_, n, rms_eps_, st_, 2 * n_embd_);
    float* x = r_ + 2 * rows * e;
    lin(d_proj_, r_, x, n);
    const bool fuse_norm = !opt_.dump && (n_embd_ % 32) == 0;
    if (fuse_norm && n < kStageRows) {
        kernels::native_add_rms_norm_q8_1(x, nullptr, fp(layers_[(size_t) n_layer_].attn_norm), xn_, xq_, n_embd_, n,
                                          rms_eps_, sum_threads(n_embd_), st_);
    } else {
        rms_norm(x, fp(layers_[(size_t) n_layer_].attn_norm), xn_, n_embd_, n, rms_eps_, st_);
        if (n < kStageRows) kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    }
    return x;
}

// The rows the draft block's attention keeps for tokens [first, n) of a call that has run: token i is at pos() + i,
// and hn_'s row i is the model's output for the token before it.  A row is all a later guess reads of a token, so
// the rest of the block is not computed for it.  Then the call's last output is the one the next token pairs with.
void Engine::draft_rows(const int32_t* tokens, int first, int n) {
    const size_t e = (size_t) n_embd_;
    if (block_layer_ && first < n) {
        draft_input(tokens + first, pos_ + first, hn_ + (size_t) first * e, n - first);
        block_rows(pos_ + first, n - first);
    }
    copy2(hn_ + (size_t) n * e, hn_, n_embd_, nullptr, nullptr, 0, st_);
    ahead_pos_ = -1;
}

// One token through the draft block, at pos() + i.  The first token's row is then what draft_rows() would leave
// for it, and eval() and keep() skip it; the rows of the guesses after it are written again when the positions get
// their real tokens.
void Engine::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;   // the block's output, which stands in for the model's from the second guess on
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);
    block_attend(pos_ + i, 1);
    const bool fuse_norm = !opt_.dump && (n_embd_ % 32) == 0;
    if (fuse_norm) {
        kernels::native_add_rms_norm_q8_1(x, ao_, fp(L.ffn_norm), xn_, xq_, n_embd_, 1, rms_eps_,
                                          sum_threads(n_embd_), st_);
    } else {
        axpy(ao_, 1.f, x, n_embd_, true, st_);
        rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
        kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    }
    tok_ = nullptr;   // a guess's row has no token of the sequence
    bool draft_card = false;
    if (L.moe && d_slots_ && !opt_.dump && !L.cpu_only && !L.slot.empty() && n_used_ <= card_rows()) {
        bool all_in = true;
        for (int e = 0; e < n_expert_; ++e)
            if (!L.slot[(size_t) e]) { all_in = false; break; }
        if (all_in) {
            if (h_slots_.size() != layers_.size() * (size_t) n_expert_) {
                h_slots_.assign(layers_.size() * (size_t) n_expert_, nullptr);
            }
            bool same = true;
            for (int e = 0; e < n_expert_; ++e)
                if (h_slots_[(size_t) n_layer_ * n_expert_ + e] != L.slot[(size_t) e]) { same = false; break; }
            if (!same) {
                std::copy(L.slot.begin(), L.slot.end(), h_slots_.begin() + (ptrdiff_t) n_layer_ * n_expert_);
                ck(cudaMemcpy(d_slots_ + (size_t) n_layer_ * n_expert_, L.slot.data(),
                              (size_t) n_expert_ * sizeof(void*), cudaMemcpyHostToDevice),
                   "draft expert slots");
            }
            router_scores(L, 1);
            moe_shared(L, n_layer_, 1);
            draft_card = moe_card(L, n_layer_, 1);
        }
    }
    if (!draft_card) {
        moe_router(L, 1);
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
        moe_shared(L, n_layer_, 1);
        if (moe(L, n_layer_, 1)) moe_add(1);
    }
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    if (fuse_norm && head.type != kTypeF32 && head.type != kTypeBF16) {
        kernels::native_add_rms_norm_q8_1(x, fo_, fp(d_head_), own, xq_, n_embd_, 1, rms_eps_, sum_threads(n_embd_),
                                          st_);
        lin(head, own, logits_, 1, xq_);
    } else {
        axpy(fo_, 1.f, x, n_embd_, true, st_);
        rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
        lin(head, own, logits_, 1);
    }
    finish_logits(logits_, 1);
}

// The model's own guesses at what follows `token`, a block at once (block_mask()): the token at pos() and masks
// after it to the window's end, through every layer together and seeing each other, and each mask's own row of
// the output picks the token at its place.  The block changes no recurrent state; the rows it leaves in the
// attention caches are the window's places, which the window writes again.
void Engine::guess_block(int32_t token) {
    const int n = (int) std::min<int64_t>(opt_.window, opt_.max_context - pos_);
    block_n_ = 0;
    if (n < 2) return;
    int32_t tokens[8];
    tokens[0] = token;
    std::fill(tokens + 1, tokens + n, (int32_t) block_mask());
    block_pass_ = true;
    try {
        run(tokens, n);
    } catch (...) {
        block_pass_ = false;
        throw;
    }
    block_pass_ = false;
    Dev head = output_;   // the matrix's first rows are the common tokens'
    head.n_out = draft_rows();
    output_rows(1, n - 1, xn_);
    lin(head, xn_, wlogits_, n - 1);
    finish_logits(wlogits_, n - 1);
    for (int r = 0; r < n - 1; ++r) likeliest(wlogits_ + (size_t) r * head.n_out, head.n_out, h_block_ + r, st_);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    block_n_ = n - 1;
}

int32_t Engine::draft(int32_t token, int i, float* prob) {
    if (next_) return next_->draft(token, i, prob);   // the last card has the draft block
    MapPause map_pause(*this);
    OnCard here(device_, split_);
    if (!draft_ && !block_guess_) throw std::logic_error("draft: this model has no block that guesses ahead");
    if (token < 0 || token >= n_vocab_) throw std::runtime_error("a token id is outside the vocabulary");
    if (i < 0 || pos_ + i >= opt_.max_context) throw std::logic_error("draft: the position is outside the context");
    if (block_guess_) {
        if (i == 0) guess_block(token);
        *prob = i < block_n_ ? h_block_[i].prob : 0.f;
        return i < block_n_ ? h_block_[i].token : 0;
    }
    if (external_block_drafter()) {
        if (i == 0) {
            cover(pos_ + opt_.window);
            const int max_n = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
            block_n_ = 0;
            if (max_n > 0) draft_block(token, max_n, h_block_, block_n_);
        }
        *prob = i < block_n_ ? h_block_[i].prob : 0.f;
        return i < block_n_ ? h_block_[i].token : 0;
    }
    cover(pos_ + i + 1);
    draft_step(token, i);
    // The guess and its probability are found on the card.  On the host a vocabulary's softmax takes up to 2 ms
    // where the block is unsure, four times what the block takes.
    likeliest(logits_, draft_rows(), h_guess_, st_);
    ck(cudaStreamSynchronize(cs(st_)), "draft");
    if (i == 0) {
        ahead_pos_ = pos_;
        ahead_tok_ = token;
    }
    *prob = h_guess_->prob;
    return h_guess_->token;
}

int most_likely(const float* logits, int n) {
    const float* at = std::find(logits, logits + n, largest(logits, n));
    return at == logits + n ? 0 : (int) (at - logits);
}

}  // namespace strata::poly
