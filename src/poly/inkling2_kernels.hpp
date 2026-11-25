// src/poly/inkling2_kernels.hpp - the kernels only Inkling 2 (inkling2.cpp) uses.  The reference for each is
// llama.cpp's inkling2 graph, written out in float32 in inkling_ref.cpp; the names below are its stages.
//
// A "row" is a token.  Strides are in floats, from one token's row to the next one's, so a stream of the residual
// (Engine::r_, streams() of n_embd a token) is read and written where it lies.
#pragma once

#include <cstdint>

namespace strata::poly::ink {

/// y = x * rsqrt(mean(x^2) + eps) (* w where given), a row of n at a time.  In place when y == x and the strides agree.
void norm_rows(const float* x, int x_stride, const float* w, float* y, int y_stride, int n, int rows, float eps,
               void* stream);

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

/// The loop controller's last step: cur = cur - tanh(forget) * cur + tanh(gain) * msg.
void control_apply(float* cur, int cur_stride, const float* msg, int msg_stride, const float* gain,
                   const float* forget, int n, int rows, void* stream);

/// The causal short convolution with its residual (llama.cpp's convolve()), in place on x [rows][ch], over the
/// slot's history hist [nc - 1][hist_stride] (the oldest row first), which it leaves as the last nc - 1 inputs.
/// out[t][c] = (x[t][c] + sum_k in[t + k][c] w[c * nc + k] (+ sum_lag dyn[t][h * nc + lag] in[t + nc - 1 - lag][c]))
///             / sqrt((dyn ? 2 : 1) * nc + 1), in = the history then x, h = c / (ch / heads).
void conv(float* x, int ch, const float* w, const float* dyn, int heads, float* hist, int hist_stride, int nc,
          int rows, void* stream, float* snap = nullptr, size_t snap_stride = 0, unsigned snaps = 0);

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

/// The attention of rows tokens from position pos0 over the caches (a row a position, kv_heads * dim), with
/// the relative bias: for a key at distance d the score is q . k * scale + b, b = f16(R . rel_bias[d] - sink) for
/// d < ext and f16(-sink) beyond (the padded zero row), and the softmax has one more logit, 0.  `window`: a key at
/// distance window or more is not seen (0: every key is).  q [rows][heads * dim], r [rows][heads * n_rel],
/// sink [rows][heads], rel_bias [ext][n_rel]; out [rows][heads * dim].  score: room for chunk * heads * keys floats,
/// keys the most any token of the call sees (pos0 + rows, or window).  With at (a recorded launch), token t's
/// position is at[2 * t], read on the card, and the launches are sized for sized keys a token, at least the most
/// any token sees; pos0 is not read.
void attend(const float* q, const float* r, const float* sink, const float* rel_bias, int ext, KvSide kc,
            KvSide vc, int64_t pos0, int rows, int window, float* out, int heads, int kv_heads, int dim,
            int n_rel, float scale, float* score, size_t score_floats, void* stream, const long long* at = nullptr,
            int sized = 0);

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
               void* stream);
/// situ_rows() with each row's scale looked up by its expert: row r takes scale[ids[r]] (1 where scale is null).
/// moe_card()'s rows: a token's n_used picks one after the other, their experts in ids (on the card).
void situ_rows_ids(const float* gu, float* h, int n_ff, int rows, const int32_t* ids, const float* scale, float beta,
                   float linear_beta, void* stream);

/// Logits: the padded rows (from n_real) to -inf, the others softcapped: cap * tanh(x / cap).
void finish_logits(float* logits, int n_vocab, int n_real, int rows, float cap, void* stream);

// ---- the DFlash / DSpark draft file (dspark-Inkling-2-Mini-*.gguf) ----

/// One of the four target layers' outputs (slot 0..3), rows tokens from pos0, into dst [context, 4, n_embd] as fp16.
void dflash_store_h4(const float* src, int src_stride, uint16_t* dst, int64_t pos0, int slot, int n_embd, int rows,
                     void* stream);
/// out[t] = sum_k w4[k] * h4[t][k], the four captured layers of rows tokens mixed into one row of n_embd each.
void dflash_mix_h4(const uint16_t* h4, const float* w4, float* out, int n_embd, int rows, void* stream);
/// The draft block's attention: n_block queries [n_block, n_head, head_dim] over the fp16 context before them
/// (windowed by swa_window when > 0) and then the block's own fp32 keys and values, every position seeing every
/// other.  head_dim up to 256.
void dflash_attend(const float* q, const uint16_t* k_ctx, const uint16_t* v_ctx, const float* k_self,
                   const float* v_self, float* out, int64_t n_past, int n_block, int swa_window, int n_head, int n_kv,
                   int head_dim, float scale, void* stream);
/// DSpark's Markov head: z = [state (rank), w1_bf16[prev] (rank), h_out (n_embd), ctx (n_embd)].
void dspark_pack_z(const float* state, const uint16_t* w1_bf16, int32_t prev, const float* h_out, const float* ctx,
                   float* z, int rank, int n_embd, void* stream);
/// Its gated step on proj [3 * rank] + bias: the state moves, out_vec = tanh of the third part.
void dspark_rnn_step(float* state, const float* proj, const float* bias, float* out_vec, int rank, void* stream);
/// logits[i] += delta[i] + bias[i], i < n.
void dspark_add_bias(float* logits, const float* delta, const float* bias, int n, void* stream);

}  // namespace strata::poly::ink
