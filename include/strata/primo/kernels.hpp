// include/strata/primo/kernels.hpp - Original "primo" GPU kernel library (CUDA + HIP, MIT).
//
// Primo kernels are standalone, deterministic, vectorized primitives designed for Pro-Strata's
// unified engine (strata-poly): lossless round-major multi-call MoE prefill accumulation,
// fused residual-add + RMSNorm, vectorized BF16-to-FP32 unpacking, and DFlash/DSpark primitives.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::primo {

/// Deterministic, zero-atomic, vectorized float4 CSR weighted scatter-add for MoE prefill rounds.
///
/// For each token t in [0, n_tok):
///   fo[t * n_embd + c] += sum_{k = tok_off[t] .. tok_off[t+1] - 1} row_w[k] * dx[row_idx[k] * n_embd + c]
///
/// Tokens with tok_off[t] == tok_off[t+1] exit immediately without touching fo.
/// Addition order follows k = tok_off[t]..tok_off[t+1]-1 strictly, guaranteeing bitwise
/// determinism across runs on both CUDA and HIP.
void moe_round_accum(const float* dx, const int32_t* tok_off, const int32_t* row_idx,
                     const float* row_w, float* fo, int n_embd, int n_tok, void* stream);

/// Fused residual addition + RMSNorm in a single global-memory pass over n_rows x n_embd floats:
///   residual[r, c] += delta[r, c]
///   out[r, c] = (residual[r, c] / sqrt(mean_c(residual[r, c]^2) + eps)) * (weight ? weight[c] : 1.0f)
///
/// `residual` and `out` may alias only if the caller does not need the un-normalized residual.
void fused_add_rmsnorm(float* residual, const float* delta, const float* weight, float* out,
                       int n_embd, int n_rows, float eps, void* stream);

/// Vectorized 128-bit BF16-to-FP32 unpacker (8 BF16 elements per thread per iteration, exact IEEE bit shift).
void bf16_to_f32_vec(const uint16_t* src, float* dst, size_t n, void* stream);

/// Vectorized float4 in-place addition: dst[i] += src[i] for i in [0, n).
void add_vec_f32(float* dst, const float* src, size_t n, void* stream);

/// Batched paged FP16 KV cache append for QSA layers (`[page][kv_head][page_size][head_dim]`):
/// appends `n_tok` consecutive cells starting at `pos0` with exact IEEE-754 RNE FP32->FP16 conversion,
/// matching strata::kernels::kv_append_step bit-for-bit.
void qsa_kv_append_f16_batch(uint16_t* k_pool, uint16_t* v_pool, const int32_t* page_table,
                             int64_t pos0, int n_tok, const float* kcur, const float* vcur,
                             int kv_heads, int head_dim, int page_size, void* stream);

/// Pack embedding `en [n_tok, n_embd]` and multi-stream hidden `hn [n_tok, hc, n_embd]` into
/// `out [n_tok * hc, 2 * n_embd]` where row (t * hc + c) is `[en[t], hn[t, c]]`.
/// Used by 4-stream MTP (qwen4exp) so a single `eh_proj [2*n_embd, n_embd]` GEMM/MMVQ projects all streams.
void mtp_pack_eh(const float* en, const float* hn, float* out, int n_embd, int hc, int n_tok, void* stream);

/// DFlash/DSpark: store one target layer's residual stream `src` (strided `src_stride` floats per token)
/// into FP16 capture buffer `dst [max_ctx, 4, n_embd]` at slot `slot_idx in [0, 3]` for positions `[pos0, pos0 + n_tok)`.
void dflash_store_h4_f16(const float* src, int src_stride, uint16_t* dst, int64_t pos0, int slot_idx,
                         int n_embd, int n_tok, void* stream);

/// DFlash/DSpark: convex combination of 4 FP16 captured target layers `h4 [n_tok, 4, n_embd]` with weights `w4 [4]`.
void dflash_mix_ctx_f16(const uint16_t* h4, const float* w4, float* out, int n_embd, int n_tok, void* stream);

/// DFlash/DSpark non-causal block cross+self attention (online softmax, warp-per-head, zero scratch).
/// Queries `q [n_block, n_head, head_dim]` attend past FP16 context `k_ctx/v_ctx [n_past, n_kv, head_dim]`
/// (windowed by `swa_window` if > 0) concatenated with FP32 block keys/values `k_self/v_self [n_block, n_kv, head_dim]`.
void dflash_attend(const float* q, const uint16_t* k_ctx, const uint16_t* v_ctx,
                   const float* k_self, const float* v_self, float* out,
                   int64_t n_past, int n_block, int swa_window,
                   int n_head, int n_kv, int head_dim, float scale, void* stream);

/// DSpark RNNHead: pack `[state(rank), bf16->f32(markov_w1[prev_tok]), h_out(n_embd), markov_ctx(n_embd)]` into `z_out`.
void dspark_pack_z(const float* state, const uint16_t* markov_w1_bf16, int32_t prev_tok,
                   const float* h_out, const float* markov_ctx, float* z_out,
                   int rank, int n_embd, int order_mode, void* stream);

/// DSpark RNNHead: GRU-like step on `proj [3 * rank]` + `bias [3 * rank]` -> updates `state [rank]` & writes `out_vec [rank]`.
void dspark_rnn_step(float* state, const float* proj, const float* bias, float* out_vec, int rank, void* stream);

/// DSpark RNNHead: add `delta[i] + bias[i]` into `logits[i]` for `i in [0, n)`.
void dspark_add_bias_vec(float* logits, const float* delta, const float* bias, int n, void* stream);

}  // namespace strata::primo
