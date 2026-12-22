// src/poly/nemochonk_kernels.hpp - NemoChonk (Mistral 5) CUDA/HIP kernels:
//   - static 3-stream hyper-connection read+RMSNorm and write
//   - fused Q/K/V causal conv4 + SiLU
//   - 3-step Householder Gated DeltaProduct (GDP) with rectangular [128, 64] state + gate/norm epilogue
//   - 4-head Lightning Indexer scoring (decode + fast batched prefill)
//   - MQA sparse/dense top-k attention supporting fp16, q8_0, q4_0, and k8v4 KV caches
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::nc {

/// Static 3-stream hyper-connection read fused with RMSNorm:
///   sum[d] = w_read[0]*s[0,d] + w_read[1]*s[1,d] + w_read[2]*s[2,d]
///   out[d] = rms_norm(sum, eps)[d] * norm_w[d]
void hc_read_norm3(const float* streams, const float* w_read, const float* norm_w, float* out,
                   int n_embd, int rows, float eps, void* stream);

/// Dual static 3-stream hyper-connection read + RMSNorm (reads the 3 streams once for both attn and MoE shortcut).
void hc_read_dual3(const float* streams,
                   const float* w_a, const float* norm_a, float* out_a,
                   const float* w_b, const float* norm_b, float* out_b,
                   int n_embd, int rows, float eps, void* stream);

/// Static 3-stream hyper-connection write in place on streams [rows, 3, n_embd]:
///   new_s[dst, d] = sum_{src=0..2} w_mix[dst*3 + src] * s[src, d] + w_write[dst] * update[d]
void hc_write3(float* streams, const float* w_mix, const float* w_write, const float* update,
               int n_embd, int rows, void* stream);

/// Fused Q/K/V pack + causal depthwise conv1d (kernel=4) + SiLU.
/// Reads q [rows, d_q], k [rows, d_k], v [rows, d_v] (total channels = d_q + d_k + d_v),
/// updates state [channels, 3] (oldest first), writes out [rows, channels].
/// With snap != nullptr, writes snapshots after each token t where (snaps & (1u << t)) != 0.
void gdp_conv4_silu(const float* q, const float* k, const float* v,
                    int d_q, int d_k, int d_v,
                    float* state, const float* w, float* out, int rows, void* stream,
                    float* snap = nullptr, size_t stride = 0, unsigned snaps = 0);

/// 3-step Householder Gated DeltaProduct (GDP) recurrence + output gate & per-head RMSNorm:
///   mixed: [rows, h*(d + r*(d + v))] post-conv4-SiLU tensor (q: [h,d], k: [r,h,d], v: [r,h,v])
///   alpha: [rows, h], beta: [rows, r, h], dt: [h], a: [h] (-exp(A_log))
///   s: [h, v, d] rectangular recurrent state (col v, row d contiguous)
///   gate: [rows, h*v], o_norm: [h*v], out: [rows, h*v]
///   d must be 128, v must be 64, r must be 3.
void gdp_step(const float* mixed, const float* alpha, const float* beta,
              const float* dt, const float* a, float* s,
              const float* gate, const float* o_norm, float* out,
              int d_state, int v_dim, int n_head, int r_steps, int rows,
              float decay_min, float norm_eps, void* stream,
              float* snap = nullptr, size_t stride = 0, unsigned snaps = 0,
              void* wy_work_k = nullptr, size_t wy_work_k_bytes = 0,
              void* wy_work_v = nullptr, size_t wy_work_v_bytes = 0);

/// NemoChonk 4-head Lightning Indexer scoring:
///   score[t, p] = sum_{h=0..n_head-1} max(0, dot(q[t, h], k_cache[p])) * w[t, h] * scale
/// for 0 <= p <= pos_t (pos_t = at ? at[2*t] : pos + t). dim must be 128, n_head <= 8.
void idx_score(const float* q, const float* w, const uint16_t* k_cache,
               float* score, int score_stride, int dim, int n_head,
               int64_t pos, int rows, float scale, void* stream,
               const long long* at = nullptr, int room = 0);

/// cuBLAS FP16 Tensor Core batched Lightning Indexer scoring for prefill (non-graph, at == nullptr).
/// q_f16: scratch of >= rows * n_head * dim uint16_t; work: scratch of work_floats floats (>= n_keys * n_head).
void idx_score_batch(void* blas, const float* q, const float* w, const uint16_t* k_cache,
                     uint16_t* q_f16, float* work, size_t work_floats,
                     float* score, int score_stride, int dim, int n_head,
                     int64_t pos, int rows, float scale, void* stream);

/// NemoChonk MQA attention (kv_heads = 1, dim = 256, n_head <= 32):
///   - When sel == nullptr: dense causal attention over positions [0, pos_t]
///   - When sel != nullptr: sparse attention over min(pos_t + 1, n_top) selected rows in sel[t * sel_stride + ...]
///   - Supports fp16 (kq8.codes == nullptr), q8_0, q4_0, and k8v4 KV caches.
void mqa_attend(const float* q, const uint16_t* k_f16, const uint16_t* v_f16,
                Kvq8 kq8, Kvq8 vq8, const int32_t* sel, int sel_stride, int n_top,
                float* out, int dim, int n_head, float scale, int64_t pos, int rows,
                void* stream, const long long* at = nullptr);

/// Fused NemoChonk MoE tail:
///   out_stream_update = shared[d] + routed_proj[d], then hc_write3 into streams!
void hc_write3_add(float* streams, const float* w_mix, const float* w_write,
                   const float* a, const float* b, int n_embd, int rows, void* stream);

/// Incremental 3-stream hyper-connection add (after hc_write3 already applied w_mix and shared expert):
///   streams[t, dst, d] += w_write[dst] * update[t, d]
void hc_add_write3(float* streams, const float* w_write, const float* update,
                   int n_embd, int rows, void* stream);

}  // namespace strata::poly::nc
