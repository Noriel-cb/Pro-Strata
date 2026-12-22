// src/poly/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <mutex>
#include <numeric>

namespace strata::poly {
namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsPerDownTask = 16;

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
// 4-row BF16 dot product: loads the activation vector `a` once into YMM registers and FMA-accumulates 4 output
// rows (`w0..w3`) in parallel, cutting activation bandwidth 4x and hiding FMA latency on Zen 2/3/4/5 & Intel.
static inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, lo);
    return _mm_cvtss_f32(_mm_add_ss(lo, shuf));
}

static inline __m256 load_bf16_8(const uint16_t* p) {
    __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
    return _mm256_castsi256_ps(u32);
}

static inline void dot_bf16_x4(int n, const uint16_t* w0, const uint16_t* w1, const uint16_t* w2, const uint16_t* w3,
                               const uint16_t* a, float out[4]) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        const __m256 xv = load_bf16_8(a + k);
        s0 = _mm256_fmadd_ps(load_bf16_8(w0 + k), xv, s0);
        s1 = _mm256_fmadd_ps(load_bf16_8(w1 + k), xv, s1);
        s2 = _mm256_fmadd_ps(load_bf16_8(w2 + k), xv, s2);
        s3 = _mm256_fmadd_ps(load_bf16_8(w3 + k), xv, s3);
    }
    float r0 = hsum256_ps(s0), r1 = hsum256_ps(s1), r2 = hsum256_ps(s2), r3 = hsum256_ps(s3);
    auto bf = [](uint16_t u) {
        uint32_t bits = uint32_t(u) << 16;
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    };
    for (; k < n; ++k) {
        const float xv = bf(a[k]);
        r0 += bf(w0[k]) * xv;
        r1 += bf(w1[k]) * xv;
        r2 += bf(w2[k]) * xv;
        r3 += bf(w3[k]) * xv;
    }
    out[0] = r0;
    out[1] = r1;
    out[2] = r2;
    out[3] = r3;
}

// Multi-token AVX2+FMA MXFP4 (type 39) x Q8_0 row kernel: decodes each 17-byte MXFP4 block ONCE and multiplies
// across NT tokens simultaneously, cutting DDR5 weight bandwidth by up to 4x on speculative decode windows.
// Matches ggml_vec_dot_mxfp4_q8_0 math identically (kvalues_mxfp4, e8m0_half, Q8_0 scales).
static inline float mxfp4_e8m0_half(uint8_t e) {
    const uint32_t bits = (e < 2) ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

template <int NT>
static void mxfp4_avx2_rows_nt(const uint8_t* w, size_t row_bytes, int n_cols, const void* const* acts,
                               float* const* outs, int r0, int r1) {
    static constexpr int8_t kLut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kLut));
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256i mone = _mm256_set1_epi16(1);
    const int nb = n_cols / 32;
    const uint8_t* actp[NT];
    for (int t = 0; t < NT; ++t) actp[t] = reinterpret_cast<const uint8_t*>(acts[t]);

    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w + (size_t) r * row_bytes;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const uint8_t* xb = wr + (size_t) ib * 17;
            const float dw = mxfp4_e8m0_half(xb[0]);
            const __m128i qs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 1));
            const __m128i lo = _mm_shuffle_epi8(lut128, _mm_and_si128(qs, m4b));
            const __m128i hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(qs, 4), m4b));
            const __m256i q4b = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            // q4b values are in [-12, +12], so abs_epi8 is exact unsigned [0, 12]
            const __m256i aq4 = _mm256_abs_epi8(q4b);
            for (int t = 0; t < NT; ++t) {
                const uint8_t* yb = actp[t] + (size_t) ib * 34;
                uint16_t d16;
                std::memcpy(&d16, yb, 2);
                const float dy = ggml_fp16_to_fp32(d16);
                const __m256i q8b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yb + 2));
                const __m256i sq8 = _mm256_sign_epi8(q8b, q4b);
                const __m256i p16 = _mm256_maddubs_epi16(aq4, sq8);
                const __m256i p32 = _mm256_madd_epi16(p16, mone);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * dy), _mm256_cvtepi32_ps(p32), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) outs[t][r] = hsum256_ps(acc[t]);
    }
}

static void mxfp4_avx2_rows(const uint8_t* w, size_t row_bytes, int n_cols, const void* const* acts, int nt,
                            float* const* outs, int r0, int r1) {
    for (int t0 = 0; t0 < nt;) {
        const int rem = nt - t0;
        if (rem >= 4) {
            mxfp4_avx2_rows_nt<4>(w, row_bytes, n_cols, acts + t0, outs + t0, r0, r1);
            t0 += 4;
        } else if (rem == 3) {
            mxfp4_avx2_rows_nt<3>(w, row_bytes, n_cols, acts + t0, outs + t0, r0, r1);
            t0 += 3;
        } else if (rem == 2) {
            mxfp4_avx2_rows_nt<2>(w, row_bytes, n_cols, acts + t0, outs + t0, r0, r1);
            t0 += 2;
        } else {
            mxfp4_avx2_rows_nt<1>(w, row_bytes, n_cols, acts + t0, outs + t0, r0, r1);
            t0 += 1;
        }
    }
}
#endif
// About a millisecond of pause instructions before a worker sleeps; STRATA_WORKER_SPINS=N for another count (a
// laptop whose CPU is not the lane that matters cools down with a few hundred).
const int kSpinsBeforeSleep = [] {
    const char* v = std::getenv("STRATA_WORKER_SPINS");
    return v && std::atoi(v) >= 0 ? std::atoi(v) : 20000;
}();

const ggml_type_traits_cpu* traits(int type) { return ggml_get_type_traits_cpu((ggml_type) type); }

void init_once() {
    static std::once_flag once;
    std::call_once(once, [] { ggml_cpu_init(); });
}

thread_local bool in_task = false;   // this thread is running a task of a batch

}  // namespace

Workers::Workers(int threads) {
    for (int i = 1; i < threads; ++i) th_.emplace_back([this] { loop(); });
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.
bool Workers::drain(Batch& b) {
    bool ran = false;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        b.left.fetch_sub(1, std::memory_order_release);
        ran = true;
    }
    return ran;
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing users_ at zero for long.  When a batch has been posted since the worker last looked, it counts itself
// in users_ and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop() {
    int idle = 0;
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                users_.fetch_add(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                users_.fetch_sub(1);
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (++idle < kSpinsBeforeSleep) {
            _mm_pause();
            continue;
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
    }
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    drain(b);
    cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
    while (b.left.load(std::memory_order_acquire) != 0) _mm_pause();
    while (users_.load() != 0) _mm_pause();
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    init_once();
    for (const int type : {gu_type, d_type}) {
        const ggml_type_traits_cpu* t = traits(type);
        const ggml_type_traits_cpu* a = t && t->vec_dot ? traits(t->vec_dot_type) : nullptr;
        if (a == nullptr || a->from_float == nullptr) {
            err = "ggml-cpu has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % ggml_blck_size((ggml_type) type) || n % ggml_blck_size(t->vec_dot_type)) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late, const std::function<void(int)>* wait,
                 const ExpertSitu* situ, bool no_gate, float relu_sqr_clamp) {
    init_once();
    const ggml_type_traits_cpu* tg = traits(gu_type);
    const ggml_type_traits_cpu* tu = traits(u_type);
    const ggml_type_traits_cpu* td = traits(d_type);
    const size_t gu_row = ggml_row_size((ggml_type) gu_type, n_embd);
    const size_t u_row = ggml_row_size((ggml_type) u_type, n_embd);
    const size_t d_row = ggml_row_size((ggml_type) d_type, n_ff);
    const size_t a_bytes = ggml_row_size(tg->vec_dot_type, n_embd);
    const size_t au_bytes = ggml_row_size(tu->vec_dot_type, n_embd);
    const size_t h_bytes = ggml_row_size(td->vec_dot_type, n_ff);
    const bool own_act = !no_gate && tu->vec_dot_type != tg->vec_dot_type;   // up's dot product takes another quantization

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, act_u, hq;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run;
    act.resize((size_t) rows * a_bytes);
    if (own_act) act_u.resize((size_t) rows * au_bytes);
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    // Byte-identical AVX2 Q8_K quantizer (~5-8x faster than ggml-cpu's scalar quantize_row_q8_K_ref)
    // and bit-exact multi-token SIMD dot kernels from strata_kernels_cpu (read weights once across nt tokens).
    auto env_flag_set = [](const char* name) noexcept -> bool {
        const char* v = std::getenv(name);
        return v != nullptr && std::atoi(v) != 0;
    };
    auto env_flag_default_on = [](const char* name) noexcept -> bool {
        const char* v = std::getenv(name);
        return v == nullptr || std::atoi(v) != 0;
    };
    static const bool cpu_avx2 = strata::kernels::cpu::cpu_avx2_ok();
    static const bool cpu_avx512 = strata::kernels::cpu::cpu_avx512_ok() && !env_flag_set("STRATA_NO_IQ512");
    static const bool use_q8k_avx2 = cpu_avx2 && !env_flag_set("STRATA_NO_Q8K_AVX2");
    static const bool use_mt_simd = cpu_avx2 && env_flag_default_on("STRATA_POLY_CPU_MT");
    auto is_iq512x = [](int t) noexcept { return strata::kernels::cpu::iq512x_supported(t); };
    auto is_kq512 = [](int t) noexcept { return strata::kernels::cpu::kq512_supported(t); };
    auto is_iq256x = [](int t) noexcept { return strata::kernels::cpu::iq256x_supported(t); };
    // AVX-512 VNNI/VPOPCNT kernels (iq512x + kq512) beat ggml-cpu even at nt == 1 (especially IQ2/IQ3/Q8_0/Q4_K).
    // On non-AVX-512 AVX2 CPUs (e.g. Steam Deck Zen 2):
    // - IQ1_M (29) iq256x_rows is ~3x faster than ggml-cpu from nt >= 2;
    // - K-quants / Q8_0 / Q5_1 are faster in ggml-cpu's -march=native path than generic AVX2 kq256_rows (+8.8% Gemma 4 PP);
    // - other IQ2/IQ3/IQ4 AVX2 kernels win only at full 8-token prefill tiles (avoiding small-nt overhead on Qwen3.6).
    auto mt_min_nt = [&](int t, int n_cols) noexcept -> int {
        if (!use_mt_simd) return 999999;
        if (cpu_avx512 && is_iq512x(t) && (n_cols % 256) == 0) return 1;
        if (cpu_avx512 && is_kq512(t) && ((t == 12 && (n_cols % 256) == 0) || (t != 12 && (n_cols % 32) == 0))) return 1;
        if (is_iq256x(t) && (n_cols % 256) == 0) return (cpu_avx512 || t == 29) ? 2 : 8;
        if (t == 23 && (n_cols % 256) == 0) return cpu_avx512 ? 2 : 8;
        if (t == 20 && (n_cols % 32) == 0) return cpu_avx512 ? 2 : 8;
        if (cpu_avx512 && t == GGML_TYPE_MXFP4 && (n_cols % 32) == 0) return 1;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        if (t == GGML_TYPE_MXFP4 && (n_cols % 32) == 0) return 2;
#endif
        return 999999;
    };
    auto mt_rows = [&](int t, const uint8_t* w, size_t row_bytes, int n_cols, const void* const* acts, int nt,
                       float* const* outs, int r0, int r1) {
        if (cpu_avx512 && t == GGML_TYPE_MXFP4) {
            strata::kernels::cpu::mxfp4_avx512_rows(w, row_bytes, n_cols, acts, nt, outs, r0, r1);
            return;
        }
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        if (t == GGML_TYPE_MXFP4) {
            mxfp4_avx2_rows(w, row_bytes, n_cols, acts, nt, outs, r0, r1);
            return;
        }
#endif
        if (cpu_avx512 && is_iq512x(t)) {
            strata::kernels::cpu::iq512x_rows(t, w, row_bytes, n_cols, acts, nt, outs, r0, r1);
        } else if (cpu_avx512 && is_kq512(t)) {
            strata::kernels::cpu::kq512_rows(t, w, row_bytes, n_cols, acts, nt, outs, r0, r1);
        } else if (is_iq256x(t)) {
            strata::kernels::cpu::iq256x_rows(t, w, row_bytes, n_cols, acts, nt, outs, r0, r1);
        } else if (t == 23) {
            // IQ4_XS (23): route through iq256_rows (tiles by 4) rather than iq256x_rows (dot_rows_wide int16 overflows at nt >= 7).
            strata::kernels::cpu::iq256_rows(t, w, row_bytes, n_cols, acts, nt, outs, r0, r1);
        } else {
            strata::kernels::cpu::iq4nl256_down_rows(w, row_bytes, n_cols, acts, nt, outs, r0, r1);
        }
    };
    auto quant_row = [&](ggml_type qtype, void (*fallback)(const float*, void*, int64_t), const float* src, void* dst,
                         int64_t len) {
        if (use_q8k_avx2 && qtype == GGML_TYPE_Q8_K) {
            strata::kernels::cpu::q8k_quant_avx2(src, dst, len);
        } else {
            fallback(src, dst, len);
        }
    };

    uint8_t* actp = act.data();
    const ggml_type tg_act_type = tg->vec_dot_type;
    const auto act_from = traits(tg_act_type)->from_float;
    // With q8k_quant_avx2 (~0.4 us/row), quantizing <= 8 rows inline avoids a threadpool wake+barrier per layer.
    const int inline_q_max = (use_q8k_avx2 && tg_act_type == GGML_TYPE_Q8_K) ? 8 : 4;
    if (rows <= inline_q_max) {
        for (int t = 0; t < rows; ++t)
            quant_row(tg_act_type, act_from, x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd);
    } else {
        workers.run(rows, [&](int t) {
            quant_row(tg_act_type, act_from, x + (size_t) t * n_embd, actp + (size_t) t * a_bytes, n_embd);
        });
    }
    uint8_t* actup = actp;
    if (own_act) {
        actup = act_u.data();
        const ggml_type tu_act_type = tu->vec_dot_type;
        const auto au_from = traits(tu_act_type)->from_float;
        const int inline_qu_max = (use_q8k_avx2 && tu_act_type == GGML_TYPE_Q8_K) ? 8 : 4;
        if (rows <= inline_qu_max) {
            for (int t = 0; t < rows; ++t)
                quant_row(tu_act_type, au_from, x + (size_t) t * n_embd, actup + (size_t) t * au_bytes, n_embd);
        } else {
            workers.run(rows, [&](int t) {
                quant_row(tu_act_type, au_from, x + (size_t) t * n_embd, actup + (size_t) t * au_bytes, n_embd);
            });
        }
    }
    const size_t au_step = own_act ? au_bytes : a_bytes;

    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    // the runs in the order their products are taken: the late experts' last, so their reads go on meanwhile
    static thread_local std::vector<int> order;
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    float* hp = h.data();
    uint8_t* hqp = hq.data();
    const ggml_type td_act_type = td->vec_dot_type;
    const auto hq_from = traits(td_act_type)->from_float;
    const int min_g = mt_min_nt(gu_type, n_embd);
    const int min_u = mt_min_nt(u_type, n_embd);
    const int min_d = mt_min_nt(d_type, n_ff);
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
    // For large no_gate MXFP4 experts (NemoChonk n_ff=4096), widen task block to 64 rows (2 Q8_0 blocks)
    // and quantize Q8_0 directly inside each worker task from L1-hot gtile, eliminating hp DRAM traffic and
    // the trailing single-threaded quant_row bottleneck!
    const int rows_per_task = (no_gate && td_act_type == GGML_TYPE_Q8_0 && (n_ff % 32) == 0 && n_ff >= 2048) ? 64 : kRowsPerTask;
    const bool direct_q8_0 = no_gate && td_act_type == GGML_TYPE_Q8_0 && (n_ff % 32) == 0 &&
                             (rows_per_task % 32) == 0 && rows_per_task <= 64;
    const int gu_tasks = (n_ff + rows_per_task - 1) / rows_per_task;
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    const bool bf16_gu = !no_gate && gu_type == GGML_TYPE_BF16 && u_type == GGML_TYPE_BF16 &&
                         tg->vec_dot_type == GGML_TYPE_BF16 && tu->vec_dot_type == GGML_TYPE_BF16;
    const bool bf16_d = d_type == GGML_TYPE_BF16 && td->vec_dot_type == GGML_TYPE_BF16;
    // Fuse intermediate hq quantization onto whichever worker completes the last row chunk of each expert run,
    // eliminating an entire thread-pool barrier per layer and keeping hp hot in L1/L2 cache.
    // Stack buffer for common <= 256 expert runs avoids heap new/delete per layer.
    std::atomic<int> run_left_stack[256];
    std::vector<std::atomic<int>> run_left_heap;
    std::atomic<int>* run_left = run_left_stack;
    if (n_run > 256) {
        run_left_heap = std::vector<std::atomic<int>>((size_t) n_run);
        run_left = run_left_heap.data();
    }
    for (int u = 0; u < n_run; ++u) run_left[u].store(gu_tasks, std::memory_order_relaxed);
    auto apply_act = [&](float g, float u, float gu_scale) -> float {
        if (no_gate) {
            if (gu_scale != 1.f) g *= gu_scale;
            if (g <= 0.f) return 0.f;
            const float y = relu_sqr_clamp > 0.f ? relu_sqr_clamp * std::tanh(g * (1.f / relu_sqr_clamp)) : g;
            return y * y;
        }
        if (gu_scale != 1.f) {
            g *= gu_scale;
            u *= gu_scale;
        }
        if (situ) {
            const float sg = situ->beta * std::tanh(g / situ->beta) / (1.f + std::exp(-g));
            const float su = situ->linear_beta > 0.f ? situ->linear_beta * std::tanh(u / situ->linear_beta) : u;
            return sg * su;
        }
        if (gelu) return 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
        return g / (1.f + std::exp(-g)) * u;
    };
    workers.run(first + n_run * gu_tasks, [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
        if (late && late[byp[i0]]) (*wait)(byp[i0]);
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * rows_per_task, r1 = std::min(n_ff, r0 + rows_per_task);
        int r = r0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        if (bf16_gu) {
            for (; r + 4 <= r1; r += 4) {
                const uint16_t* g0 = reinterpret_cast<const uint16_t*>(e.gate + (size_t) (r + 0) * gu_row);
                const uint16_t* g1 = reinterpret_cast<const uint16_t*>(e.gate + (size_t) (r + 1) * gu_row);
                const uint16_t* g2 = reinterpret_cast<const uint16_t*>(e.gate + (size_t) (r + 2) * gu_row);
                const uint16_t* g3 = reinterpret_cast<const uint16_t*>(e.gate + (size_t) (r + 3) * gu_row);
                const uint16_t* u0 = reinterpret_cast<const uint16_t*>(e.up + (size_t) (r + 0) * u_row);
                const uint16_t* u1 = reinterpret_cast<const uint16_t*>(e.up + (size_t) (r + 1) * u_row);
                const uint16_t* u2 = reinterpret_cast<const uint16_t*>(e.up + (size_t) (r + 2) * u_row);
                const uint16_t* u3 = reinterpret_cast<const uint16_t*>(e.up + (size_t) (r + 3) * u_row);
                for (int i = i0; i < i1; ++i) {
                    const int j = byp[i];
                    const uint16_t* a = reinterpret_cast<const uint16_t*>(actp + (size_t) experts[j].row * a_bytes);
                    float gv[4], uv[4];
                    dot_bf16_x4(n_embd, g0, g1, g2, g3, a, gv);
                    dot_bf16_x4(n_embd, u0, u1, u2, u3, a, uv);
                    const float sc = experts[j].gu_scale;
                    float* dst = hp + (size_t) j * n_ff + r;
                    for (int k = 0; k < 4; ++k) dst[k] = apply_act(gv[k], uv[k], sc);
                }
            }
        }
#else
        (void) bf16_gu;
#endif
        const int nt_run = i1 - i0;
        const bool run_gu_simd = r < r1 && (nt_run >= min_g || (!no_gate && nt_run >= min_u));
        if (run_gu_simd) {
            constexpr int kMtMax = 8;
            constexpr int kTileMax = 64;
            const int mr = r1 - r;
            alignas(64) float gtile[kMtMax][kTileMax];
            alignas(64) float utile[kMtMax][kTileMax];
            for (int c0 = i0; c0 < i1; c0 += kMtMax) {
                const int m = std::min(kMtMax, i1 - c0);
                const void* ga[kMtMax];
                const void* ua[kMtMax];
                float* gp[kMtMax];
                float* up[kMtMax];
                for (int k = 0; k < m; ++k) {
                    const int j = byp[c0 + k];
                    ga[k] = actp + (size_t) experts[j].row * a_bytes;
                    ua[k] = actup + (size_t) experts[j].row * au_step;
                    gp[k] = gtile[k];
                    up[k] = utile[k];
                }
                if (m >= min_g) {
                    mt_rows(gu_type, e.gate + (size_t) r * gu_row, gu_row, n_embd, ga, m, gp, 0, mr);
                } else {
                    for (int q = 0; q < mr; ++q) {
                        const uint8_t* gate = e.gate + (size_t) (r + q) * gu_row;
                        for (int k = 0; k < m; ++k) tg->vec_dot(n_embd, &gtile[k][q], 0, gate, 0, ga[k], 0, 1);
                    }
                }
                if (!no_gate) {
                    if (m >= min_u) {
                        mt_rows(u_type, e.up + (size_t) r * u_row, u_row, n_embd, ua, m, up, 0, mr);
                    } else {
                        for (int q = 0; q < mr; ++q) {
                            const uint8_t* upw = e.up + (size_t) (r + q) * u_row;
                            for (int k = 0; k < m; ++k) tu->vec_dot(n_embd, &utile[k][q], 0, upw, 0, ua[k], 0, 1);
                        }
                    }
                }
                for (int k = 0; k < m; ++k) {
                    const int j = byp[c0 + k];
                    const float sc = experts[j].gu_scale;
                    if (direct_q8_0 && (mr % 32) == 0 && (r % 32) == 0) {
                        for (int q = 0; q < mr; ++q) gtile[k][q] = apply_act(gtile[k][q], 0.f, sc);
                        hq_from(gtile[k], hqp + (size_t) j * h_bytes + (size_t) (r / 32) * 34, mr);
                    } else {
                        float* dst = hp + (size_t) j * (size_t) n_ff + r;
                        for (int q = 0; q < mr; ++q) dst[q] = apply_act(gtile[k][q], no_gate ? 0.f : utile[k][q], sc);
                    }
                }
            }
            r = r1;
        }
        for (; r < r1; ++r) {
            const uint8_t* gate = e.gate + (size_t) r * gu_row;
            const uint8_t* up = no_gate ? nullptr : e.up + (size_t) r * u_row;
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                const uint8_t* a = actp + (size_t) experts[j].row * a_bytes;
                const uint8_t* au = actup + (size_t) experts[j].row * au_step;
                float g = 0.f, uv = 0.f;
                tg->vec_dot(n_embd, &g, 0, gate, 0, a, 0, 1);
                if (!no_gate) tu->vec_dot(n_embd, &uv, 0, up, 0, au, 0, 1);
                hp[(size_t) j * n_ff + r] = apply_act(g, uv, experts[j].gu_scale);
            }
        }
        if (direct_q8_0 && !run_gu_simd && ((r1 - r0) % 32) == 0 && (r0 % 32) == 0) {
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                hq_from(hp + (size_t) j * n_ff + r0, hqp + (size_t) j * h_bytes + (size_t) (r0 / 32) * 34, r1 - r0);
            }
        } else if (!direct_q8_0 && run_left[(size_t) u].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                quant_row(td_act_type, hq_from, hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff);
            }
        }
    });

    const int d_tasks = (n_embd + kRowsPerDownTask - 1) / kRowsPerDownTask;
    workers.run(d_tasks, [&](int t) {
        static thread_local std::vector<float> one;   // an output value of every use
        const int r0 = t * kRowsPerDownTask, r1 = std::min(n_embd, r0 + kRowsPerDownTask);
        int r = r0;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        if (bf16_d) {
            one.resize((size_t) n * 4);
            float* s = one.data();
            for (; r + 4 <= r1; r += 4) {
                for (int u = 0; u < n_run; ++u) {
                    const uint8_t* base = experts[byp[runp[u]]].down;
                    const uint16_t* w0 = reinterpret_cast<const uint16_t*>(base + (size_t) (r + 0) * d_row);
                    const uint16_t* w1 = reinterpret_cast<const uint16_t*>(base + (size_t) (r + 1) * d_row);
                    const uint16_t* w2 = reinterpret_cast<const uint16_t*>(base + (size_t) (r + 2) * d_row);
                    const uint16_t* w3 = reinterpret_cast<const uint16_t*>(base + (size_t) (r + 3) * d_row);
                    for (int i = runp[u]; i < runp[u + 1]; ++i) {
                        const int j = byp[i];
                        const uint16_t* ha = reinterpret_cast<const uint16_t*>(hqp + (size_t) j * h_bytes);
                        dot_bf16_x4(n_ff, w0, w1, w2, w3, ha, s + (size_t) j * 4);
                    }
                }
                int j = 0;
                for (int row = 0; row < rows; ++row) {
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                    for (; j < n && experts[j].row == row; ++j) {
                        const float wt = experts[j].weight;
                        a0 += wt * s[(size_t) j * 4 + 0];
                        a1 += wt * s[(size_t) j * 4 + 1];
                        a2 += wt * s[(size_t) j * 4 + 2];
                        a3 += wt * s[(size_t) j * 4 + 3];
                    }
                    float* dst = out + (size_t) row * n_embd + r;
                    dst[0] = a0;
                    dst[1] = a1;
                    dst[2] = a2;
                    dst[3] = a3;
                }
            }
        }
#else
        (void) bf16_d;
#endif
        if (r < r1) {
            const int mr = r1 - r;
            one.resize((size_t) mr * (size_t) n);
            float* s = one.data();
            // Expert-major traversal keeps each expert's contiguous rows [r, r1) hot in L1/L2 and enables
            // bit-exact multi-token SIMD when multiple tokens share an expert; compact stack tile [kMtMax][16]
            // (1 KiB total) avoids the 8 KiB power-of-2 L1d cache-set conflict on Zen 2 / Zen 4.
            constexpr int kMtMax = 8;
            alignas(64) float dtile[kMtMax][kRowsPerDownTask];
            for (int u = 0; u < n_run; ++u) {
                const int i0 = runp[u], i1 = runp[u + 1];
                const uint8_t* base = experts[byp[i0]].down;
                const int nt_u = i1 - i0;
                if (nt_u >= min_d) {
                    for (int c0 = i0; c0 < i1; c0 += kMtMax) {
                        const int m = std::min(kMtMax, i1 - c0);
                        if (m >= min_d) {
                            const void* ha[kMtMax];
                            float* dp[kMtMax];
                            for (int k = 0; k < m; ++k) {
                                ha[k] = hqp + (size_t) byp[c0 + k] * h_bytes;
                                dp[k] = dtile[k];
                            }
                            mt_rows(d_type, base + (size_t) r * d_row, d_row, n_ff, ha, m, dp, 0, mr);
                            for (int q = 0; q < mr; ++q) {
                                float* sr = s + (size_t) q * (size_t) n;
                                for (int k = 0; k < m; ++k) sr[byp[c0 + k]] = dtile[k][q];
                            }
                        } else {
                            for (int rr = r; rr < r1; ++rr) {
                                const uint8_t* down = base + (size_t) rr * d_row;
                                float* sr = s + (size_t) (rr - r) * (size_t) n;
                                for (int k = 0; k < m; ++k) {
                                    const int j = byp[c0 + k];
                                    td->vec_dot(n_ff, sr + j, 0, down, 0, hqp + (size_t) j * h_bytes, 0, 1);
                                }
                            }
                        }
                    }
                } else {
                    for (int rr = r; rr < r1; ++rr) {
                        const uint8_t* down = base + (size_t) rr * d_row;
                        float* sr = s + (size_t) (rr - r) * (size_t) n;
                        for (int i = i0; i < i1; ++i)
                            td->vec_dot(n_ff, sr + byp[i], 0, down, 0, hqp + (size_t) byp[i] * h_bytes, 0, 1);
                    }
                }
            }
            for (int rr = r; rr < r1; ++rr) {
                const float* sr = s + (size_t) (rr - r) * (size_t) n;
                int j = 0;
                for (int row = 0; row < rows; ++row) {
                    float acc = 0.f;
                    for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * sr[j];
                    out[(size_t) row * n_embd + rr] = acc;
                }
            }
        }
    });
}

}  // namespace strata::poly
