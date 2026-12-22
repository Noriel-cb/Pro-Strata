// src/poly/direct_read.hpp - Pro-Strata: coalesced unbuffered prompt reads (STRATA_PROMPT_DIRECT) for strata-poly.
//
// Ported from strata's FileExpertSource::read_direct (src/core/expert_source.cpp:1614-1679, 1901-2161):
//   - Linux: O_DIRECT + kernel AIO (SYS_io_setup / SYS_io_submit / SYS_io_getevents), queue depth 256, merging
//     touching 4 KiB-aligned windows up to 32 MiB so cold prompt reads bypass the page cache without churning hot
//     decode experts out of RAM.
//   - Windows: CreateFileW(FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED) + overlapped ReadFile, merging windows
//     within 1 MiB (kGap) up to 32 MiB so NTFS does not serialize small unbuffered reads on mapped GGUF shards.
// Pure C++/OS header (no CUDA), tested on the host by poly_phase1_test.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <cerrno>
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <sys/vfs.h>
#include <unistd.h>
#endif

namespace strata::poly {

struct DirectSpan {
    int file = -1;       ///< index into DirectReader's opened paths
    uint64_t off = 0;    ///< byte offset in that file
    size_t len = 0;      ///< bytes to read
    uint8_t* dst = nullptr;
};

class DirectReader {
public:
    DirectReader() = default;
    ~DirectReader() { close(); }
    DirectReader(const DirectReader&) = delete;
    DirectReader& operator=(const DirectReader&) = delete;

    bool is_open() const { return !handles_.empty(); }
    size_t size() const { return handles_.size(); }

    void close() {
#if defined(_WIN32)
        for (void* h : handles_)
            if (h && h != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) h);
#elif defined(__linux__)
        for (void* h : handles_) {
            const int fd = (int) (intptr_t) h;
            if (fd >= 0) ::close(fd);
        }
#endif
        handles_.clear();
    }

    bool open(const std::vector<std::string>& paths, std::string& why, bool force = false) {
        close();
        if (paths.empty()) {
            why = "no model files";
            return false;
        }
#if defined(_WIN32)
        (void) force;
        for (const std::string& path : paths) {
            const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
            std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
            if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wide);
            HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                why = "cannot open " + path + " unbuffered (error " +
                      std::to_string((unsigned long long) GetLastError()) + ")";
                close();
                return false;
            }
            handles_.push_back((void*) h);
        }
        why = "Windows FILE_FLAG_NO_BUFFERING overlapped";
        return true;
#elif defined(__linux__)
        constexpr unsigned long kV9fsMagic = 0x01021997ul;   // WSL /mnt/* 9p virtual FS: O_DIRECT is ~2x slower
        for (const std::string& path : paths) {
            if (!force) {
                struct statfs st {};
                if (::statfs(path.c_str(), &st) == 0 && (unsigned long) st.f_type == kV9fsMagic) {
                    why = "9p virtual filesystem (buffered reads faster; set STRATA_PROMPT_DIRECT=1 to force)";
                    close();
                    return false;
                }
            }
            const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (fd < 0) {
                why = "cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + ")";
                close();
                return false;
            }
            handles_.push_back((void*) (intptr_t) fd);
        }
        why = "Linux O_DIRECT AIO";
        return true;
#else
        (void) paths;
        (void) force;
        why = "no unbuffered direct reader on this platform";
        return false;
#endif
    }

    /// Read all `n` spans in one coalesced unbuffered batch. Returns false on any I/O or bounds error (caller falls
    /// back to buffered reads). If `par` is provided, the final aligned-buffer -> dst scatter runs in parallel across
    /// the caller's thread pool (avoiding single-threaded pinned-memory memcpy overhead). Thread-safe across engines
    /// via thread_local scratch buffers.
    bool read_batch(const DirectSpan* spans, size_t n,
                    const std::function<void(int, const std::function<void(int)>&)>* par = nullptr,
                    const std::function<void()>* while_io = nullptr) const {
        if (n == 0) {
            if (while_io) (*while_io)();
            return true;
        }
        if (handles_.empty()) return false;
#if defined(_WIN32)
        constexpr uint64_t kSector = 4096, kGap = 64ull << 10, kMerge = 8ull << 20;
        struct Window { int file; uint64_t a0, size, skip, n; uint8_t* dst; size_t req; uint64_t in_req; };
        struct Req { HANDLE h; uint64_t a0, size, pos; uint8_t* direct_dst; size_t win_beg, win_end; };
        struct Scratch {
            uint8_t* buf = nullptr;
            size_t cap = 0;
            std::vector<HANDLE> ev;
            std::vector<OVERLAPPED> ov;
            std::vector<Window> win;
            std::vector<size_t> order;
            std::vector<Req> req;
            std::vector<DWORD> got;
            ~Scratch() {
                if (buf) VirtualFree(buf, 0, MEM_RELEASE);
                for (HANDLE e : ev) CloseHandle(e);
            }
        };
        thread_local Scratch sc;
        sc.win.clear();
        sc.win.reserve(n);
        for (size_t k = 0; k < n; ++k) {
            const DirectSpan& s = spans[k];
            if (s.len == 0) continue;
            if (!s.dst || s.file < 0 || (size_t) s.file >= handles_.size()) return false;
            const uint64_t a0 = s.off / kSector * kSector;
            const uint64_t a1 = (s.off + (uint64_t) s.len + kSector - 1) / kSector * kSector;
            sc.win.push_back({s.file, a0, a1 - a0, s.off - a0, (uint64_t) s.len, s.dst, 0, 0});
        }
        if (sc.win.empty()) {
            if (while_io) (*while_io)();
            return true;
        }
        sc.order.resize(sc.win.size());
        for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
        std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
            return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
        });
        sc.req.clear();
        int last_file = -1;
        for (size_t oi = 0; oi < sc.order.size(); ++oi) {
            const size_t w = sc.order[oi];
            Window& x = sc.win[w];
            if (!sc.req.empty() && x.file == last_file) {
                Req& q = sc.req.back();
                const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
                if (x.a0 <= end + kGap && std::max(end, xend) - q.a0 <= kMerge) {
                    if (xend > end) q.size = xend - q.a0;
                    x.req = sc.req.size() - 1;
                    x.in_req = x.a0 - q.a0;
                    q.win_end = oi + 1;
                    continue;
                }
            }
            sc.req.push_back({(HANDLE) handles_[(size_t) x.file], x.a0, x.size, 0, nullptr, oi, oi + 1});
            last_file = x.file;
            x.req = sc.req.size() - 1;
            x.in_req = 0;
        }
        // Check each merged Req for zero-copy eligibility (4 KiB-aligned off, len, and contiguous dst -> DMA straight
        // into pinned h_stage_ with zero intermediate copy); only allocate sc.buf for non-zero-copy Reqs.
        uint64_t total = 0;
        for (Req& r : sc.req) {
            uint8_t* base_dst = sc.win[sc.order[r.win_beg]].dst;
            bool zc = ((uintptr_t) base_dst & (kSector - 1)) == 0 && (r.size & (kSector - 1)) == 0;
            uint64_t covered = 0;
            for (size_t oi = r.win_beg; zc && oi < r.win_end; ++oi) {
                const Window& x = sc.win[sc.order[oi]];
                if (x.skip != 0 || x.in_req != covered || x.n != x.size || x.dst != base_dst + covered) {
                    zc = false;
                } else {
                    covered += x.n;
                }
            }
            if (zc && covered == r.size) {
                r.direct_dst = base_dst;
            } else {
                r.pos = total;
                total += r.size;
            }
        }
        if (total > sc.cap) {
            if (sc.buf) VirtualFree(sc.buf, 0, MEM_RELEASE);
            sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
            sc.buf = (uint8_t*) VirtualAlloc(nullptr, sc.cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!sc.buf) { sc.cap = 0; return false; }
        }
        while (sc.ev.size() < sc.req.size()) {
            HANDLE e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (!e) return false;
            sc.ev.push_back(e);
        }
        sc.ov.assign(sc.req.size(), OVERLAPPED{});
        size_t issued = 0;
        bool ok = true;
        for (size_t q = 0; q < sc.req.size(); ++q) {
            const Req& r = sc.req[q];
            OVERLAPPED& o = sc.ov[q];
            o.Offset = (DWORD) r.a0;
            o.OffsetHigh = (DWORD) (r.a0 >> 32);
            o.hEvent = sc.ev[q];
            ResetEvent(sc.ev[q]);
            uint8_t* const target = r.direct_dst ? r.direct_dst : (sc.buf + r.pos);
            if (!ReadFile(r.h, target, (DWORD) r.size, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) {
                ok = false;
                break;
            }
            ++issued;
        }
        // Overlap CPU RAM-to-pinned copies while NVMe overlapped ReadFile DMA is in flight!
        if (while_io && ok) (*while_io)();
        sc.got.assign(sc.req.size(), 0);
        // Pipeline scatter per completed Req so CPU copies overlap with the remaining NVMe DMA requests!
        const Scratch* sp = &sc;
        for (size_t q = 0; q < issued; ++q) {
            if (!GetOverlappedResult(sc.req[q].h, &sc.ov[q], &sc.got[q], TRUE)) {
                ok = false;
                continue;
            }
            if (!ok) continue;
            const Req& r = sc.req[q];
            for (size_t oi = r.win_beg; oi < r.win_end; ++oi) {
                const Window& x = sc.win[sc.order[oi]];
                if ((uint64_t) sc.got[q] < x.in_req + x.skip + x.n) { ok = false; break; }
            }
            if (!ok || r.direct_dst) continue;
            const size_t cnt = r.win_end - r.win_beg;
            const size_t wb = r.win_beg;
            auto scatter_q = [sp, wb](int idx) {
                const Window& x = sp->win[sp->order[wb + (size_t) idx]];
                std::memcpy(x.dst, sp->buf + sp->req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
            };
            if (par && cnt > 1) (*par)((int) cnt, scatter_q);
            else for (size_t i = 0; i < cnt; ++i) scatter_q((int) i);
        }
        return ok && issued == sc.req.size();
#elif defined(__linux__)
        constexpr uint64_t kSector = 4096, kMerge = 32ull << 20;
        constexpr long kDepth = 256;
        struct Window { int file; uint64_t a0, size, skip, n; uint8_t* dst; size_t req; uint64_t in_req; };
        struct Req { int fd; uint64_t a0, size, pos; };
        struct Scratch {
            uint8_t* buf = nullptr;
            size_t cap = 0;
            aio_context_t ctx = 0;
            std::vector<Window> win;
            std::vector<size_t> order;
            std::vector<Req> req;
            std::vector<int64_t> got;
            std::vector<iocb> cb;
            std::vector<iocb*> cbp;
            std::vector<io_event> ev;
            ~Scratch() {
                std::free(buf);
                if (ctx != 0) (void) syscall(SYS_io_destroy, ctx);
            }
        };
        thread_local Scratch sc;
        if (sc.ctx == 0 && syscall(SYS_io_setup, kDepth, &sc.ctx) != 0) {
            sc.ctx = 0;
            return false;
        }
        sc.win.clear();
        sc.win.reserve(n);
        for (size_t k = 0; k < n; ++k) {
            const DirectSpan& s = spans[k];
            if (s.len == 0) continue;
            if (!s.dst || s.file < 0 || (size_t) s.file >= handles_.size()) return false;
            const uint64_t a0 = s.off / kSector * kSector;
            const uint64_t a1 = (s.off + (uint64_t) s.len + kSector - 1) / kSector * kSector;
            sc.win.push_back({s.file, a0, a1 - a0, s.off - a0, (uint64_t) s.len, s.dst, 0, 0});
        }
        if (sc.win.empty()) {
            if (while_io) (*while_io)();
            return true;
        }
        sc.order.resize(sc.win.size());
        for (size_t w = 0; w < sc.win.size(); ++w) sc.order[w] = w;
        std::sort(sc.order.begin(), sc.order.end(), [&](size_t a, size_t b) {
            return sc.win[a].file != sc.win[b].file ? sc.win[a].file < sc.win[b].file : sc.win[a].a0 < sc.win[b].a0;
        });
        sc.req.clear();
        uint64_t total = 0;
        int last_file = -1;
        for (size_t w : sc.order) {
            Window& x = sc.win[w];
            if (!sc.req.empty() && x.file == last_file) {
                Req& q = sc.req.back();
                const uint64_t end = q.a0 + q.size, xend = x.a0 + x.size;
                if (x.a0 <= end && std::max(end, xend) - q.a0 <= kMerge) {
                    if (xend > end) {
                        total += xend - end;
                        q.size = xend - q.a0;
                    }
                    x.req = sc.req.size() - 1;
                    x.in_req = x.a0 - q.a0;
                    continue;
                }
            }
            sc.req.push_back({(int) (intptr_t) handles_[(size_t) x.file], x.a0, x.size, total});
            total += x.size;
            last_file = x.file;
            x.req = sc.req.size() - 1;
            x.in_req = 0;
        }
        if (total > sc.cap) {
            std::free(sc.buf);
            sc.cap = (size_t) ((total + (1u << 20) - 1) >> 20 << 20);
            void* p = nullptr;
            sc.buf = posix_memalign(&p, (size_t) kSector, sc.cap) == 0 ? (uint8_t*) p : nullptr;
            if (!sc.buf) { sc.cap = 0; return false; }
        }
        sc.got.assign(sc.req.size(), -1);
        sc.cb.resize(std::min<size_t>(sc.req.size(), (size_t) kDepth));
        sc.cbp.resize(sc.cb.size());
        sc.ev.resize(sc.cb.size());
        bool ok = true;
        for (size_t w0 = 0; ok && w0 < sc.req.size(); w0 += (size_t) kDepth) {
            const size_t wn = std::min<size_t>((size_t) kDepth, sc.req.size() - w0);
            for (size_t j = 0; j < wn; ++j) {
                const Req& r = sc.req[w0 + j];
                iocb& c = sc.cb[j];
                std::memset(&c, 0, sizeof c);
                c.aio_lio_opcode = IOCB_CMD_PREAD;
                c.aio_fildes = (uint32_t) r.fd;
                c.aio_buf = (uint64_t) (uintptr_t) (sc.buf + r.pos);
                c.aio_nbytes = r.size;
                c.aio_offset = (int64_t) r.a0;
                c.aio_data = (uint64_t) (w0 + j);
                sc.cbp[j] = &c;
            }
            size_t queued = 0;
            while (queued < wn) {
                const long r = syscall(SYS_io_submit, sc.ctx, (long) (wn - queued), sc.cbp.data() + queued);
                if (r > 0) { queued += (size_t) r; continue; }
                if (r < 0 && errno == EINTR) continue;
                ok = false;
                break;
            }
            if (w0 == 0 && ok && while_io) (*while_io)();
            for (size_t done = 0; done < queued;) {
                const long r = syscall(SYS_io_getevents, sc.ctx, 1L, (long) (queued - done), sc.ev.data(), nullptr);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    (void) syscall(SYS_io_destroy, sc.ctx);
                    sc.ctx = 0;
                    return false;
                }
                for (long j = 0; j < r; ++j) {
                    const io_event& e = sc.ev[(size_t) j];
                    sc.got[(size_t) e.data] = e.res;
                    if (e.res < 0) ok = false;
                }
                done += (size_t) r;
            }
        }
        if (!ok) return false;
        for (const Window& x : sc.win)
            if (sc.got[x.req] < 0 || (uint64_t) sc.got[x.req] < x.in_req + x.skip + x.n) return false;
        const Scratch* sp = &sc;   // capture pointer by value: worker threads must read THIS thread's Scratch, not their own TLS
        auto scatter = [sp](int idx) {
            const Window& x = sp->win[(size_t) idx];
            std::memcpy(x.dst, sp->buf + sp->req[x.req].pos + x.in_req + x.skip, (size_t) x.n);
        };
        if (par && sc.win.size() > 1) (*par)((int) sc.win.size(), scatter);
        else
            for (size_t i = 0; i < sc.win.size(); ++i) scatter((int) i);
        return true;
#else
        (void) spans;
        (void) n;
        return false;
#endif
    }

private:
    std::vector<void*> handles_;
};

}  // namespace strata::poly
