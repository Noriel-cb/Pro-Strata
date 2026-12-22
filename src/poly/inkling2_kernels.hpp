// src/poly/inkling2_kernels.hpp - the kernels only Inkling 2 (inkling2.cpp) uses.  The reference for each is
// llama.cpp's inkling2 graph, written out in float32 in inkling_ref.cpp; the names below are its stages.
//
// A "row" is a token.  Strides are in floats, from one token's row to the next one's, so a stream of the residual
// (Engine::r_, streams() of n_embd a token) is read and written where it lies.
#pragma once

#include "strata/poly/kernels.hpp"
#include <cstdint>

namespace strata::poly::ink {

/// y = x * rsqrt(mean(x^2) + eps) (* w where given), a row of n at a time.  In place when y == x and the strides agree.
void norm_rows(const float* x, int x_stride, const float* w, float* y, int y_stride, int n, int rows, float eps,
               void* stream);
/// Batched 3-controller RMSNorm in one launch (replaces 3 separate norm_rows launches in looped attention layers).
void norm_rows_3(float* y0, float* y1, float* y2, const float* w0, const float* w1, const float* w2,
                 int n, int rows, float eps, void* stream);

/// The depth mix (llama.cpp's mix()): for each token the states (up to kMixMax: the blocks, then the current
/// stream), each RMS-normed without a weight (eps 1e-6); for each of nq queries the softmax over the states of
/// (state . query) / sqrt(n), and the sum of the normed states by those weights.  out: [rows][nq][n].
constexpr int kMixMax = 8;
struct MixStates {
    const float* p[kMixMax];
    int stride[kMixMax];
    int n = 0;
};
void mix(const MixStates& s, const float* queries, int nq, float* out, int n, int rows, void* stream);
/// Fused mix (nq == 1) + RMS norm (+ optional Q8_1 quantization when q8 != nullptr and n % 32 == 0).
/// Saves intermediate out round-trip and 1-2 launches per layer.
void mix_norm(const MixStates& s, const float* query, const float* norm_w, float* norm_out, void* q8, int n, int rows,
              float eps, void* stream);

/// The loop controller's last step: cur = cur - tanh(forget) * cur + tanh(gain) * msg.
void control_apply(float* cur, int cur_stride, const float* msg, int msg_stride, const float* gain,
                   const float* forget, int n, int rows, void* stream);
/// Fused pair RMS norm without weights: cat[t][0..n) = rms_norm(x[t]), cat[t][n..2n) = rms_norm(msg[t]).
void norm_cat_pair(const float* x, int x_stride, const float* msg, int msg_stride, float* cat, int n, int rows,
                   float eps, void* stream);
/// Same as norm_cat_pair, rounding directly to BF16 (matches norm_cat_pair + f32_to_bf16 bit-for-bit).
void norm_cat_pair_bf16(const float* x, int x_stride, const float* msg, int msg_stride, uint16_t* cat_bf16, int n,
                        int rows, float eps, void* stream);
/// Fused control_apply + RMS norm: y = rms_norm(cur - tanh(forget)*cur + tanh(gain)*msg, norm_w, eps) -> out.
void control_apply_norm(const float* cur, int cur_stride, const float* msg, int msg_stride, const float* gain,
                        const float* forget, const float* norm_w, float* out, int out_stride, int n, int rows,
                        float eps, void* stream);
/// Fused norm(cur) | norm(msg) + ctrl_down (BF16) matvec into ch [rows][rank], for up to 3 controllers in one launch.
struct CtrlDownSet {
    const float* cur[3];
    int cur_stride[3];
    const float* msg[3];
    int msg_stride[3];
    const uint16_t* w[3];
    float* ch[3];
    int count = 0;
};
void ctrl_down_bf16(const CtrlDownSet& d, int n_embd, int rank, int rows, void* stream);
struct CtrlDownSetF32 {
    const float* cur[3];
    int cur_stride[3];
    const float* msg[3];
    int msg_stride[3];
    const float* w[3];
    float* ch[3];
    int count = 0;
};
void ctrl_down_f32(const CtrlDownSetF32& d, int n_embd, int rank, int rows, void* stream);
/// Fused ctrl_gain + ctrl_forget (BF16 / F32) matvecs + control_apply for up to 3 controllers, rows = 1..8.
/// When src[j] is non-null, reads input from src[j] (stride src_stride[j]) and writes directly into cur[j].
struct CtrlGateSet {
    float* cur[3];
    int cur_stride[3];
    const float* src[3] = {};
    int src_stride[3] = {};
    const float* msg[3];
    int msg_stride[3];
    const float* ch[3];
    const uint16_t* gw[3];
    const uint16_t* fw[3];
    int count = 0;
};
void ctrl_gate_bf16(const CtrlGateSet& g, int n_embd, int rank, int rows, void* stream);
struct CtrlGateSetF32 {
    float* cur[3];
    int cur_stride[3];
    const float* src[3] = {};
    int src_stride[3] = {};
    const float* msg[3];
    int msg_stride[3];
    const float* ch[3];
    const float* gw[3];
    const float* fw[3];
    int count = 0;
};
void ctrl_gate_f32(const CtrlGateSetF32& g, int n_embd, int rank, int rows, void* stream);

/// The causal short convolution with its residual (llama.cpp's convolve()), in place on x [rows][ch], over the
/// slot's history hist [nc - 1][hist_stride] (the oldest row first), which it leaves as the last nc - 1 inputs.
/// out[t][c] = (x[t][c] + sum_k in[t + k][c] w[c * nc + k] (+ sum_lag dyn[t][h * nc + lag] in[t + nc - 1 - lag][c]))
///             / sqrt((dyn ? 2 : 1) * nc + 1), in = the history then x, h = c / (ch / heads).
void conv(float* x, int ch, const float* w, const float* dyn, int heads, float* hist, int hist_stride, int nc,
          int rows, void* stream, float* snap = nullptr, size_t snap_stride = 0, unsigned snaps = 0);
/// Fused single-token post-attention / post-FFN conv + residual stream update (mode 0: cur += y; mode 1: save = cur,
/// cur = y).  x is read (not overwritten), history updated in place.
void conv_add(const float* x, int ch, const float* w, float* hist, int hist_stride, int nc, float* cur, int cur_stride,
              float* save, int save_stride, int mode, void* stream);
/// 2D-parallel multi-token fused post-attention / post-FFN conv + residual update (mode 0: cur += y; mode 1: save = cur,
/// cur = y).  x is read-only; hist is updated after the parallel pass with zero data races (and optional snap writes).
void conv_add_rows(const float* x, int ch, const float* w, float* hist, int hist_stride, int nc, float* cur,
                   int cur_stride, float* save, int save_stride, int mode, int rows, void* stream,
                   float* snap = nullptr, size_t snap_stride = 0, unsigned snaps = 0);

/// Each of rows * heads vectors of dim scaled by `scale` (a vector of dim for each head, when given) and then down
/// to an L2 norm of at most thr (llama.cpp's clip(): the norm plus 1e-6).
void clip(float* x, int dim, int heads, int rows, const float* scale, float thr, void* stream);

/// x[t][*] *= 1 + alpha * ln(max(1, (pos0 + t + 1) / floor)): the full layers' Q and R.  With at (a recorded
/// launch), token t's position is at[2 * t], read on the card.
void tau_scale(float* x, int width, int rows, int64_t pos0, float floor, float alpha, void* stream,
               const long long* at = nullptr);

/// x *= sigmoid(g), n values.
void sigmoid_gate(float* x, const float* g, int64_t n, void* stream);

/// x[t] += a[t] (x with its stride, a contiguous rows of n), and the plain copy between two strided row sets.
void add_rows(float* x, int x_stride, const float* a, int n, int rows, void* stream);
void copy_rows(const float* x, int x_stride, float* y, int y_stride, int n, int rows, void* stream);

/// One side of the attention caches (keys or values), a row a position of kv_heads * dim values (n).  kF16: code is
/// n halves a row.  kQ8: code is n int8 a row and scale n / 32 halves a row, value = code * scale of its 32-value
/// block (store_q8()).  kQ4: code is n / 2 bytes a row, value j of a block in the low nibble of byte j % 16 when
/// j < 16 and the high one otherwise, value = (q - 8) * scale (store_q4(), unrotated).
enum KvSideFmt { kF16 = 0, kQ8 = 1, kQ4 = 2 };
struct KvSide {
    const void* code = nullptr;
    const uint16_t* scale = nullptr;
    int fmt = kF16;
};

/// Fused single-token QKV post-projection kernel (CUDA only; HIP runs the separate launches):
/// conv(k), conv(v), clip(q), clip(k), rms(v), clip(rr), optional tau_scale(q, rr), and store k/v into cache (with ring).
struct QkvPost {
    float *q, *k, *v, *rr;
    const float *k_conv, *v_conv, *dk, *dv;
    float *k_hist, *v_hist;
    int hist_stride, nc;
    const float *q_clip, *rel_clip;
    float qk_thr, rel_thr, rms_eps;
    bool full;
    float log_floor, log_alpha;
    void *k_code, *v_code;
    uint16_t *k_scale, *v_scale;
    int kfmt, vfmt, ring;
    int64_t pos0;
    const long long* at;
    int heads, kv_heads, dim, n_rel;
    int rows = 1;
    float *k_snap = nullptr, *v_snap = nullptr;
    size_t snap_stride = 0;
    unsigned snaps = 0;
};
void qkv_post(const QkvPost& p, void* stream);

/// Scratch floats needed by split-K attend() for one token over `keys` positions.
size_t attend_floats(int heads, int kv_heads, int dim, int64_t keys);

/// The attention of rows tokens from position pos0 over the caches (a row a position, kv_heads * dim; with ring > 0,
/// position p lives at cache row p % ring), with the relative bias and optional fused sigmoid(gate).
/// Uses FlashAttention-2 (Ampere+ sm_80+) on prompt batches and parallel Split-K on decode / non-Ampere / HIP.
void attend(const float* q, const float* r, const float* sink, const float* rel_bias, int ext, KvSide kc,
            KvSide vc, int64_t pos0, int rows, int window, float* out, int heads, int kv_heads, int dim,
            int n_rel, float scale, float* score, size_t score_floats, void* stream, const long long* at = nullptr,
            int sized = 0, int ring = 0, const float* gate = nullptr);

/// The routed experts' activation, for rows of gate|up (2 * n_ff floats a row: gate, then up) into h (n_ff a row):
/// g and u times the row's expert's scale, then beta * tanh(g / beta) * sigmoid(g) * (linear_beta > 0 ?
/// linear_beta * tanh(u / linear_beta) : u) - cpu_experts' SITU.  The rows go in groups that share an expert:
/// group k is the rows start[k] to start[k + 1] - 1, with scale[k].
constexpr int kSituGroups = 128;
struct SituGroups {
    int n = 0;
    int start[kSituGroups + 1];
    float scale[kSituGroups];
};
void situ_rows(const float* gu, float* h, int n_ff, int rows, const SituGroups& g, float beta, float linear_beta,
               void* stream, void* q8 = nullptr);
/// situ_rows() with each row's scale looked up by its expert: row r takes scale[ids[r]] (1 where scale is null).
/// moe_card()'s rows: a token's n_used picks one after the other, their experts in ids (on the card).
/// With q8 != nullptr (n_ff % 32 == 0), also quantizes h directly into Q8_1 blocks in the same launch.
void situ_rows_ids(const float* gu, float* h, int n_ff, int rows, const int32_t* ids, const float* scale, float beta,
                   float linear_beta, void* stream, void* q8 = nullptr);

/// Logits: the padded rows (from n_real) to -inf, the others softcapped: cap * tanh(x / cap).
void finish_logits(float* logits, int n_vocab, int n_real, int rows, float cap, void* stream);

// ---- the DFlash / DSpark draft file (dspark-Inkling-2-Mini-*.gguf) ----

/// One of the four target layers' outputs (slot 0..3), rows tokens from pos0 (or at[2*t] when at != nullptr),
/// into dst [ring_or_ctx, 4, n_embd] as fp16 (modulo ring when ring > 0).
void dflash_store_h4(const float* src, int src_stride, uint16_t* dst, int64_t pos0, int slot, int n_embd, int rows,
                     void* stream, int ring = 0, const long long* at = nullptr);
/// out[t] = sum_k w4[k] * h4[(pos + t) % ring][k], the four captured layers of rows tokens mixed into one row of n_embd.
/// When at != nullptr, pos = at[0] + at_offset (for graph-captured draft_block reading pos - 1).
void dflash_mix_h4(const uint16_t* h4, const float* w4, float* out, int n_embd, int rows, void* stream,
                   int64_t pos0 = 0, int ring = 0, const long long* at = nullptr, int at_offset = 0);
/// Scratch floats needed by split-K dflash_attend() for `n_kv` KV heads and `n_block * (n_head / n_kv)` rows.
size_t dflash_attend_floats(int n_head, int n_kv, int n_block, int head_dim);
/// The draft block's attention: n_block queries [n_block, n_head, head_dim] over the fp16 context before them
/// (windowed by swa_window when > 0, ring-wrapped by ring when > 0, with n_past from at[0] when at != nullptr)
/// and then the block's own fp32 keys and values, every position seeing every other.  Uses split-K when part != nullptr.
void dflash_attend(const float* q, const uint16_t* k_ctx, const uint16_t* v_ctx, const float* k_self,
                   const float* v_self, float* out, int64_t n_past, int n_block, int swa_window, int n_head, int n_kv,
                   int head_dim, float scale, void* stream, int ring = 0, const long long* at = nullptr,
                   float* part = nullptr, size_t part_floats = 0);
/// DSpark's Markov head: z = [state (rank), w1_bf16[prev] (rank), h_out (n_embd), ctx (n_embd)].
/// When prev_dev != nullptr, reads token id from *prev_dev clamped to [0, n_real - 1] on device (zero host sync!).
void dspark_pack_z(const float* state, const uint16_t* w1_bf16, int32_t prev, const float* h_out, const float* ctx,
                   float* z, int rank, int n_embd, void* stream, const int32_t* prev_dev = nullptr, int n_real = 0);
/// Its gated step on proj [3 * rank] + bias: the state moves, out_vec = tanh of the third part.
void dspark_rnn_step(float* state, const float* proj, const float* bias, float* out_vec, int rank, void* stream);
/// Fused dspark_add_bias + optional softcap + likeliest (argmax + prob) without writing logits back to HBM.
void dspark_bias_likeliest(const float* logits, const float* delta, const float* bias, int n_real, float cap,
                           Likeliest* out, void* stream);

}  // namespace strata::poly::ink
