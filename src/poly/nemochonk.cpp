// src/poly/nemochonk.cpp - Mistral 5 / NemoChonk layers.
// Reference math: llama.cpp src/models/nemochonk.cpp (PR #35028 + #35052).
#include "nemochonk.hpp"

#include "nemochonk_kernels.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace strata::poly {
namespace {

constexpr int kHc = 3;
constexpr int kConv = 4;
constexpr int kHouseholder = 3;
constexpr float kReluClamp = 16.0f;
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr size_t kScoreBytes = size_t(128) << 20;

}  // namespace

void NemoChonk::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    hc_head_read_ = Dev{};
    n_recr_ = 0;
}

int NemoChonk::streams() const { return kHc; }

void NemoChonk::check_draft_block() {
    const Block& B = blocks_[(size_t) n_layer_];
    if (B.recr || !B.has_moe)
        throw std::runtime_error("nemochonk: expected the embedded MTP block to be MQA + MoE; --no-draft loads without it");
}

void NemoChonk::load_geometry() {
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported nemochonk model: ") + what);
    };

    const int n_all = n_layer_ + (block_layer_ ? 1 : 0);
    n_head_ = shape_i("attention.head_count");
    head_dim_ = shape_i("attention.key_length");
    norm_eps_ = shape_f("attention.layer_norm_epsilon");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");

    ssm_conv_ = shape_i("ssm.conv_kernel");
    ssm_heads_ = shape_i("ssm.group_count");
    ssm_d_state_ = shape_i("ssm.state_size");
    ssm_d_inner_ = shape_i("ssm.inner_size");
    const int dt_rank = shape_i("ssm.time_step_rank");
    ssm_r_ = kHouseholder;
    if (const MetaValue* dm = find("ssm.decay_min"); dm && dm->is_num()) ssm_decay_min_ = (float) dm->num();

    hc_mult_ = shape_i("hyper_connection.count");
    moe_latent_ = shape_i("moe_latent_size");
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;

    const MetaValue* rbs = find("router_bias_space");
    need(rbs && rbs->type == MetaType::STRING && (rbs->s == "score" || rbs->s == "logit"),
         "router_bias_space must be 'score' or 'logit'");
    router_bias_on_logits_ = (rbs->s == "logit");

    need(hc_mult_ == kHc, "hyper_connection.count is not 3");
    need(ssm_conv_ == kConv, "ssm.conv_kernel is not 4");
    need(ssm_d_state_ == 128 && ssm_heads_ > 0 && dt_rank == ssm_heads_ && ssm_d_inner_ == 64 * ssm_heads_,
         "unsupported GDP dimensions (expected d_state=128, v_dim=64, dt_rank==group_count)");
    ssm_v_dim_ = ssm_d_inner_ / ssm_heads_;
    conv_dim_ = ssm_heads_ * (ssm_d_state_ + ssm_r_ * (ssm_d_state_ + ssm_v_dim_));

    need(n_head_ > 0 && n_head_ <= 32 && head_dim_ == 256 && shape_i("attention.value_length") == head_dim_,
         "expected MQA head_dim == 256 and n_head <= 32");
    need(idx_dim_ == 128 && idx_heads_ > 0 && idx_heads_ <= 8 && idx_top_k_ > 0,
         "unsupported Lightning Indexer dimensions");
    need(shape_i("expert_gating_func") == 2, "expected sigmoid expert gating (expert_gating_func == 2)");
    need(shape_i("expert_shared_count") == 1, "expected expert_shared_count == 1");
    need(moe_latent_ > 0 && moe_latent_ % 32 == 0 && moe_latent_ <= n_embd_, "bad moe_latent_size");

    // Check KV cache shape compatibility
    if (const std::string why = kv_shape_refusal("nemochonk", opt_.kv_format, {1, head_dim_, 0}); !why.empty())
        throw std::runtime_error(why);

    // Per-layer arrays: feed_forward_length, expert_feed_forward_length, attention.head_count_kv
    auto read_arr = [&](const char* key, std::vector<int>& dst) {
        const MetaValue* v = find(key);
        need(v != nullptr, key);
        dst.assign((size_t) n_all, 0);
        if (v->type == MetaType::ARRAY) {
            need((int) v->items.size() >= n_all, key);
            for (int i = 0; i < n_all; ++i) dst[(size_t) i] = (int) v->items[(size_t) i].u;
        } else {
            std::fill(dst.begin(), dst.end(), (int) v->u);
        }
    };
    read_arr("feed_forward_length", layer_ff_);
    read_arr("expert_feed_forward_length", layer_ff_exp_);
    read_arr("attention.head_count_kv", layer_kv_heads_);

    n_ff_ = 0;
    for (int i = 0; i < n_all; ++i) {
        n_ff_ = std::max(n_ff_, layer_ff_[(size_t) i]);
        need(layer_kv_heads_[(size_t) i] == 0 || layer_kv_heads_[(size_t) i] == 1,
             "attention.head_count_kv must be 0 (GDP) or 1 (MQA)");
        need(!(layer_ff_[(size_t) i] > 0 && layer_ff_exp_[(size_t) i] > 0),
             "layer cannot have both dense FFN and MoE");
        if (layer_ff_exp_[(size_t) i] > 0)
            need(layer_ff_exp_[(size_t) i] == n_ff_exp_, "uniform expert_feed_forward_length required");
    }

    // Configure Engine for NemoChonk's Latent No-Gate Squared-ReLU MoE + fast BF16 warp GEMV!
    exp_dim_ = moe_latent_;
    no_gate_ = true;
    relu_sqr_clamp_ = kReluClamp;
    bf16_warp_ = true;
    clamp_exp_.assign((size_t) n_all, INFINITY);
    clamp_shexp_.assign((size_t) n_all, INFINITY);
}

void NemoChonk::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(il, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    B.draft_blk = (il >= n_layer_);
    B.recr = (layer_kv_heads_[(size_t) il] == 0);
    B.has_moe = (layer_ff_exp_[(size_t) il] > 0);
    B.has_ffn = (layer_ff_[(size_t) il] > 0) || B.has_moe;
    L.fixed = !B.draft_blk;   // CUDA graphs record trunk layers cleanly (pos via at_)

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    if (!B.draft_blk) {
        B.hc_attn_read = f32("hc_attn_read.weight", kHc);
        B.hc_attn_write = f32("hc_attn_write.weight", kHc);
        B.hc_attn_mix = f32("hc_attn_mix.weight", kHc, kHc);
    }

    if (B.recr) {
        const int64_t d = (int64_t) ssm_heads_ * ssm_d_state_;
        const int64_t v = (int64_t) ssm_d_inner_;
        B.wq = mat("attn_q.weight", n_embd_, d);
        B.wk = mat("attn_k.weight", n_embd_, d * ssm_r_);
        B.wv = mat("attn_v.weight", n_embd_, v * ssm_r_);
        B.wo = mat("attn_output.weight", v, n_embd_);
        B.wg = mat("attn_gate.weight", n_embd_, v);
        B.conv = f32("ssm_conv1d.weight", ssm_conv_, conv_dim_);
        B.ssm_alpha = mat("ssm_alpha.weight", n_embd_, ssm_heads_);
        B.ssm_beta = mat("ssm_beta.weight", n_embd_, (int64_t) ssm_heads_ * ssm_r_);
        B.ssm_a = f32("ssm_a.weight", ssm_heads_);
        B.ssm_dt_b = f32("ssm_dt.bias", ssm_heads_);
        B.ssm_norm = f32("ssm_norm.weight", v);
        ++n_recr_;
    } else {
        B.wq = mat("attn_q.weight", n_embd_, (int64_t) n_head_ * head_dim_);
        B.wk = mat("attn_k.weight", n_embd_, head_dim_);
        B.wv = mat("attn_v.weight", n_embd_, head_dim_);
        B.wo = mat("attn_output.weight", (int64_t) n_head_ * head_dim_, n_embd_);

        B.idx_q_norm = f32("indexer.q_norm.weight", n_embd_);
        B.idx_q_norm_b = f32("indexer.q_norm.bias", n_embd_);
        B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_);
        B.idx_q_b = mat("indexer.attn_q_b.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
    }

    if (B.has_ffn) {
        L.ffn_norm = f32("ffn_norm.weight", n_embd_);
        if (!B.draft_blk) {
            B.hc_ffn_read = f32("hc_ffn_read.weight", kHc);
            B.hc_ffn_write = f32("hc_ffn_write.weight", kHc);
            B.hc_ffn_mix = f32("hc_ffn_mix.weight", kHc, kHc);
        }
        if (!B.has_moe) {
            B.ffn_up = mat("ffn_up.weight", n_embd_, layer_ff_[(size_t) il]);
            B.ffn_down = mat("ffn_down.weight", layer_ff_[(size_t) il], n_embd_);
        } else {
            if (!B.draft_blk) B.hc_moe_read = f32("hc_moe_read.weight", kHc);
            if (const TensorInfo* pn = tensor(il, "ffn_pre_exp_norm.weight"))
                B.pre_exp_norm = upload(pn, blk(il, "ffn_pre_exp_norm.weight"), n_embd_, 1, kF32);
            B.latent_down = mat("ffn_latent_down.weight", n_embd_, moe_latent_);
            B.latent_up = mat("ffn_latent_up.weight", moe_latent_, n_embd_);
            B.routed_norm = f32("ffn_routed_norm.weight", moe_latent_);

            // Routed MXFP4 no-gate experts + router gate_inp (shared expert has no gate tensor, loaded below)
            load_moe(il, /*shared=*/false);
            L.sh_up = mat("ffn_up_shexp.weight", n_embd_, n_ff_shexp_);
            L.sh_down = mat("ffn_down_shexp.weight", n_ff_shexp_, n_embd_);

            B.probs_b.assign((size_t) n_expert_, 0.f);
            if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
                if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
                    throw std::runtime_error(b->name + " expected F32 [" + std::to_string(n_expert_) + "]");
                home(*b).payload(*b);
                std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
                B.probs_b_dev = upload(b, blk(il, "exp_probs_b.bias"), n_expert_, 1, kF32);
            }
        }
    }

    if (il == n_layer_ - 1) {
        hc_head_read_ = upload(gg_->find("hc_head_read.weight"), "hc_head_read.weight", kHc, 1, kF32);
    }
}

size_t NemoChonk::recurrent_floats() const {
    return (size_t) n_recr_ * ((size_t) 3 * conv_dim_ + (size_t) ssm_heads_ * ssm_v_dim_ * ssm_d_state_);
}

int NemoChonk::widest() const {
    return std::max({n_head_ * head_dim_, ssm_d_inner_, n_ff_, n_ff_shexp_, 2 * n_embd_});
}

void NemoChonk::alloc_caches() {
    const KvFmt f = opt_.kv_format;
    const bool kq4 = kv_keys_q4(f), vq4 = kv_values_q4(f);
    if (kv_blocks(f) && !sel_) {
        if (f == KvFmt::kK8V4)
            std::fprintf(stderr, "strata-poly: k8v4 KV cache: %zu B/row K (q8_0), %zu B/row V (q4_0, rotated)\n",
                         code_row(false) + scale_row(), code_row(true) + scale_row());
        else
            std::fprintf(stderr, "strata-poly: %s KV cache: %zu B/row%s\n",
                         kv_name(f), code_row(kq4) + scale_row(), kq4 ? " (rotated)" : "");
    }
    const size_t past_n = (size_t) 3 * conv_dim_;
    const size_t s_n = (size_t) ssm_heads_ * ssm_v_dim_ * ssm_d_state_;
    const size_t kv_row = (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    float* st = state_;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.recr) {
            B.past = st;
            st += past_n;
            B.s = st;
            st += s_n;
        } else {
            if (kv_blocks(f)) {
                B.k_codes = (int8_t*) kv_alloc(code_row(kq4), 1);
                B.k_scales = (uint16_t*) kv_alloc(scale_row(), 1);
                B.v_codes = (int8_t*) kv_alloc(code_row(vq4), 1);
                B.v_scales = (uint16_t*) kv_alloc(scale_row(), 1);
            } else {
                B.keys = (uint16_t*) kv_alloc(kv_row, 1);
                B.vals = (uint16_t*) kv_alloc(kv_row, 1);
            }
            B.idx_keys = (uint16_t*) kv_alloc(idx_row, 1);
        }
    }
    score_stride_ = opt_.max_context;
    score_rows_ = (int) std::clamp<size_t>(kScoreBytes / ((size_t) score_stride_ * sizeof(float)), 1, (size_t) rows_);
    if (!sel_) sel_ = (int32_t*) dmalloc((size_t) rows_ * (size_t) idx_top_k_ * sizeof(int32_t), "indexer sel");
}

void NemoChonk::assign_scratch() {
    const size_t n = (size_t) rows_;
    const size_t q_d = (size_t) ssm_heads_ * ssm_d_state_;
    shortcut_ = fbuf(n * (size_t) n_embd_);
    sh_out_ = fbuf(n * (size_t) n_embd_);
    rlat_ = fbuf(n * (size_t) moe_latent_);

    gdp_q_ = fbuf(n * q_d);
    gdp_k_ = fbuf(n * (size_t) ssm_r_ * q_d);
    gdp_v_ = fbuf(n * (size_t) ssm_r_ * (size_t) ssm_d_inner_);
    gdp_mixed_ = fbuf(n * (size_t) conv_dim_);
    gdp_g_ = fbuf(n * (size_t) ssm_d_inner_);
    gdp_alpha_ = fbuf(n * (size_t) ssm_heads_);
    gdp_beta_ = fbuf(n * (size_t) ssm_r_ * (size_t) ssm_heads_);
    gdp_out_ = fbuf(n * (size_t) ssm_d_inner_);

    q_ = fbuf(n * (size_t) n_head_ * (size_t) head_dim_);
    k_ = fbuf(n * (size_t) head_dim_);
    v_ = fbuf(n * (size_t) head_dim_);
    att_ = fbuf(n * (size_t) n_head_ * (size_t) head_dim_);
    iq_norm_ = fbuf(n * (size_t) n_embd_);
    iq_ = fbuf(n * (size_t) idx_heads_ * (size_t) idx_dim_);
    ik_ = fbuf(n * (size_t) idx_dim_);
    iw_ = fbuf(n * (size_t) idx_heads_);
    score_ = fbuf((size_t) score_rows_ * (size_t) score_stride_);
}

void NemoChonk::shift_rows(ptrdiff_t by) {
    Engine::shift_rows(by);
    cur_ += by * n_embd_;
    shortcut_ += by * n_embd_;
    sh_out_ += by * n_embd_;
}

int NemoChonk::head_key(int il, int n) const {
    const Block& B = blocks_[(size_t) il];
    if (B.recr) return 0;
    return (pos_ + n <= idx_top_k_) ? 0 : (1 + room_key(n));
}

void NemoChonk::run_gdp(Block& B, int n) {
    const bool prof = prof_.on;
    double tp = prof ? prof_sync(st_) : 0.0;
    // All 6 projections share cur_ [n, n_embd_]: use lin_group (1 BF16 convert in prefill, fused multi-GEMV in decode!)
    const Dev* ws[6] = {&B.wq, &B.wk, &B.wv, &B.wg, &B.ssm_alpha, &B.ssm_beta};
    float* ys[6] = {gdp_q_, gdp_k_, gdp_v_, gdp_g_, gdp_alpha_, gdp_beta_};
    lin_group(ws, ys, 6, cur_, n);
    if (prof) { const double t1 = prof_sync(st_); prof_.proj += t1 - tp; tp = t1; }

    float* const p_snap = snap_bits_ ? snap_at_ + (size_t) (B.past - state_) : nullptr;
    float* const s_snap = snap_bits_ ? snap_at_ + (size_t) (B.s - state_) : nullptr;
    const int d_q = ssm_heads_ * ssm_d_state_;
    const int d_k = ssm_r_ * d_q;
    const int d_v = ssm_r_ * ssm_d_inner_;

    nc::gdp_conv4_silu(gdp_q_, gdp_k_, gdp_v_, d_q, d_k, d_v,
                       B.past, fp(B.conv), gdp_mixed_, n, st_, p_snap, rec_n_, snap_bits_);
    const size_t wy_k_bytes = (size_t) rows_ * (size_t) d_k * sizeof(float);
    const size_t wy_v_bytes = (size_t) rows_ * (size_t) d_v * sizeof(float);
    nc::gdp_step(gdp_mixed_, gdp_alpha_, gdp_beta_, fp(B.ssm_dt_b), fp(B.ssm_a), B.s,
                 gdp_g_, fp(B.ssm_norm), gdp_out_, ssm_d_state_, ssm_v_dim_, ssm_heads_, ssm_r_, n,
                 ssm_decay_min_, rms_eps_, st_, s_snap, rec_n_, snap_bits_,
                 gdp_k_, wy_k_bytes, gdp_v_, wy_v_bytes);
    if (prof) { const double t1 = prof_sync(st_); prof_.conv += t1 - tp; tp = t1; }
    lin(B.wo, gdp_out_, ao_, n);
    if (prof) { const double t1 = prof_sync(st_); prof_.out += t1 - tp; }
}

void NemoChonk::store_mqa_kv(Block& B, const float* k_in, const float* v_in, int64_t pos, int n, const long long* at) {
    const KvFmt f = opt_.kv_format;
    if (kv_blocks(f)) {
        const bool kq4 = kv_keys_q4(f), vq4 = kv_values_q4(f);
        if (kq4) {
            // k_in is scratch k_; safe to rotate in place
            hadamard256(const_cast<float*>(k_in), (int64_t) n, st_);
            if (at) store_q4_at(k_in, (uint8_t*) B.k_codes, B.k_scales, head_dim_, at, n, 0, st_);
            else store_q4(k_in, (uint8_t*) B.k_codes, B.k_scales, head_dim_, pos, n, st_);
        } else {
            if (at) store_q8_at(k_in, B.k_codes, B.k_scales, head_dim_, at, n, 0, st_);
            else store_q8(k_in, B.k_codes, B.k_scales, head_dim_, pos, n, st_);
        }
        if (vq4) {
            hadamard256(const_cast<float*>(v_in), (int64_t) n, st_);
            if (at) store_q4_at(v_in, (uint8_t*) B.v_codes, B.v_scales, head_dim_, at, n, 0, st_);
            else store_q4(v_in, (uint8_t*) B.v_codes, B.v_scales, head_dim_, pos, n, st_);
        } else {
            if (at) store_q8_at(v_in, B.v_codes, B.v_scales, head_dim_, at, n, 0, st_);
            else store_q8(v_in, B.v_codes, B.v_scales, head_dim_, pos, n, st_);
        }
    } else {
        if (at) {
            store_f16_at(k_in, B.keys, head_dim_, at, n, 0, st_);
            store_f16_at(v_in, B.vals, head_dim_, at, n, 0, st_);
        } else {
            store_f16(k_in, B.keys, head_dim_, pos, n, st_);
            store_f16(v_in, B.vals, head_dim_, pos, n, st_);
        }
    }
}

void NemoChonk::run_mqa(Block& B, const float* x_in, int64_t pos, int n) {
    const bool prof = prof_.on;
    double tp = prof ? prof_sync(st_) : 0.0;
    const long long* at = recording_ ? at_ : nullptr;
    const int sized = recording_ ? room(n) : 0;
    const bool use_indexer = (pos + n > idx_top_k_);

    // Project Q, K, V, indexer K (and indexer proj if indexer is active) in one grouped call sharing x_in!
    if (use_indexer) {
        const Dev* ws[5] = {&B.wq, &B.wk, &B.wv, &B.idx_k, &B.idx_proj};
        float* ys[5] = {q_, k_, v_, ik_, iw_};
        lin_group(ws, ys, 5, x_in, n);
    } else {
        const Dev* ws[4] = {&B.wq, &B.wk, &B.wv, &B.idx_k};
        float* ys[4] = {q_, k_, v_, ik_};
        lin_group(ws, ys, 4, x_in, n);
    }
    if (prof) { const double t1 = prof_sync(st_); prof_.proj += t1 - tp; tp = t1; }

    // Always update KV cache and indexer K cache (even for pos < idx_top_k_ so future tokens > 2048 have them!)
    store_mqa_kv(B, k_, v_, pos, n, at);
    layer_norm(ik_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), ik_, idx_dim_, n, norm_eps_, st_);
    if (at) store_f16_at(ik_, B.idx_keys, idx_dim_, at, n, 0, st_);
    else store_f16(ik_, B.idx_keys, idx_dim_, pos, n, st_);

    const int32_t* sel_ptr = nullptr;
    if (use_indexer) {
        layer_norm(x_in, fp(B.idx_q_norm), fp(B.idx_q_norm_b), iq_norm_, n_embd_, n, norm_eps_, st_);
        lin(B.idx_q_b, iq_norm_, iq_, n);
        const float iscale = 1.0f / std::sqrt((float) (idx_dim_ * idx_heads_));
        const size_t work_floats = (size_t) rows_ * (size_t) conv_dim_;
        const size_t qf16_cap = (size_t) rows_ * (size_t) ssm_heads_ * (size_t) ssm_d_state_ * 2;
        for (int t = 0, c = 0; t < n; t += c) {
            c = std::min(score_rows_, n - t);
            const long long* at_t = at ? at + 2 * t : nullptr;
            const size_t qf16_need = (size_t) c * (size_t) idx_heads_ * (size_t) idx_dim_;
            if (!at && c >= 8 && blas_ && qf16_need <= qf16_cap) {
                nc::idx_score_batch(blas_, iq_ + (size_t) t * idx_heads_ * idx_dim_, iw_ + (size_t) t * idx_heads_,
                                    B.idx_keys, reinterpret_cast<uint16_t*>(gdp_q_), gdp_mixed_, work_floats,
                                    score_, score_stride_, idx_dim_, idx_heads_, pos + t, c, iscale, st_);
            } else {
                nc::idx_score(iq_ + (size_t) t * idx_heads_ * idx_dim_, iw_ + (size_t) t * idx_heads_,
                              B.idx_keys, score_, score_stride_, idx_dim_, idx_heads_, pos + t, c, iscale, st_, at_t, sized);
            }
            dsv4_select(score_, score_stride_, sel_ + (size_t) t * idx_top_k_, idx_top_k_, idx_top_k_, 1,
                        pos + t, c, st_, at_t);
        }
        sel_ptr = sel_;
    }

    const KvFmt f = opt_.kv_format;
    const bool kq4 = kv_keys_q4(f), vq4 = kv_values_q4(f);
    if (kq4) hadamard256(q_, (int64_t) n * n_head_, st_);
    const Kvq8 kq8 = kv_blocks(f) ? Kvq8{B.k_codes, B.k_scales, kq4} : Kvq8{};
    const Kvq8 vq8 = kv_blocks(f) ? Kvq8{B.v_codes, B.v_scales, vq4} : Kvq8{};
    const float attn_scale = 1.0f / std::sqrt((float) head_dim_);

    nc::mqa_attend(q_, B.keys, B.vals, kq8, vq8, sel_ptr, idx_top_k_, idx_top_k_,
                   att_, head_dim_, n_head_, attn_scale, pos, n, st_, at);
    if (vq4) hadamard256(att_, (int64_t) n * n_head_, st_);
    if (prof) { const double t1 = prof_sync(st_); prof_.attn += t1 - tp; tp = t1; }
    lin(B.wo, att_, ao_, n);
    if (prof) { const double t1 = prof_sync(st_); prof_.out += t1 - tp; }
}

bool NemoChonk::early_route_head(int il, int n) const {
    static const bool env_early = [] {
        const char* v = std::getenv("STRATA_NC_EARLY_ROUTE");
        return !v || v[0] != '0';
    }();
    if (!env_early || opt_.dump || block_pass_ || il < 0 || il >= n_layer_) return false;
    const Block& B = blocks_[(size_t) il];
    const Layer& L = layers_[(size_t) il];
    return B.has_moe && !B.draft_blk && !batched(L, n) && !layer_card_ready(il);
}

void NemoChonk::layer_pre_route(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    // Compute BOTH attention input (cur_) and MoE shortcut input (shortcut_) BEFORE attention!
    nc::hc_read_dual3(r_, fp(B.hc_attn_read), fp(L.attn_norm), cur_,
                      fp(B.hc_moe_read), fp(B.pre_exp_norm), shortcut_, n_embd_, n, rms_eps_, st_);
    // Fuse latent_down + current router (+ next-layer prefetch router) in ONE multi-GEMV reading shortcut_ once!
    int next_j = -1;
    size_t part = 0;
    if (prefetch_k_ > 0 && !block_pass_ && n <= 16 && ahead_dev_ && h_ahead_) {
        for (size_t q = 0; q < 8; ++q)
            if (ev_ == ev_row_[q]) part = q;
        int j = il + 1;
        while (j < n_layer_ && !layers_[(size_t) j].moe) ++j;
        if (j < n_layer_) next_j = j;
    }
    if (next_j >= 0) {
        const size_t ne = (size_t) n_expert_;
        float* d_ahead = ahead_dev_ + part * 16 * ne;
        const Dev* ws[3] = {&B.latent_down, &L.gate_inp, &layers_[(size_t) next_j].gate_inp};
        float* ys[3] = {xn_, rl_, d_ahead};
        lin_group(ws, ys, 3, shortcut_, n);
        copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * moe_latent_, st_);
        ck(cudaMemcpyAsync(h_ahead_ + part * 16 * ne, d_ahead, (size_t) n * ne * sizeof(float),
                           cudaMemcpyDeviceToHost, cs(st_)),
           "read ahead");
    } else {
        const Dev* ws[2] = {&B.latent_down, &L.gate_inp};
        float* ys[2] = {xn_, rl_};
        lin_group(ws, ys, 2, shortcut_, n);
        copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * moe_latent_, st_);
    }
}

void NemoChonk::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    if (pre_routed_) {
        // hc_read_dual3, latent_down, router_scores and D2H copy already ran in layer_pre_route() BEFORE ev_!
        // Quantize xn_ -> xq_ now (after ev_ has woken the CPU!) while GPU executes attention + shared expert in parallel.
        kernels::native_quantize_q8_1(xn_, xq_, moe_latent_ * n, 1, st_);
        if (B.recr) run_gdp(B, n);
        else run_mqa(B, cur_, pos_, n);
        nc::hc_write3(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, n, st_);
        const double tf0 = prof_.on ? prof_sync(st_) : 0.0;
        nc::hc_read_norm3(r_, fp(B.hc_ffn_read), fp(L.ffn_norm), cur_, n_embd_, n, rms_eps_, st_);
        if (prof_.on) prof_.ffn_in += prof_sync(st_) - tf0;
        return;
    }
    // Read attention input (and pre-attention shortcut for MoE layers in one fused read of the 3 HC streams!)
    if (B.has_moe) {
        nc::hc_read_dual3(r_, fp(B.hc_attn_read), fp(L.attn_norm), cur_,
                          fp(B.hc_moe_read), fp(B.pre_exp_norm), shortcut_, n_embd_, n, rms_eps_, st_);
    } else {
        nc::hc_read_norm3(r_, fp(B.hc_attn_read), fp(L.attn_norm), cur_, n_embd_, n, rms_eps_, st_);
    }
    dbg("attn_in", il, cur_, n_embd_);

    if (B.recr) run_gdp(B, n);
    else run_mqa(B, cur_, pos_, n);
    dbg("attn", il, ao_, n_embd_);

    nc::hc_write3(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, n, st_);

    if (!B.has_ffn) return;

    // Read post-attention FFN input into cur_
    const double tf0 = prof_.on ? prof_sync(st_) : 0.0;
    nc::hc_read_norm3(r_, fp(B.hc_ffn_read), fp(L.ffn_norm), cur_, n_embd_, n, rms_eps_, st_);
    if (!B.has_moe) {
        // Dense squared-ReLU FFN (blocks 0, 1, 38, 39)
        const int ff_w = layer_ff_[(size_t) il];
        lin(B.ffn_up, cur_, g_, n);
        relu_sqr_clamp(g_, h_, (int64_t) n * ff_w, relu_sqr_clamp_, st_);
        lin(B.ffn_down, h_, ao_, n);
        nc::hc_write3(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), ao_, n_embd_, n, st_);
        if (prof_.on) prof_.ffn_in += prof_sync(st_) - tf0;
        return;
    }

    // Latent Shortcut MoE: project shortcut_ [n, 3072] -> xn_ [n, 768] (routed expert input)
    if (batched(L, n)) {
        // Prefill: fuse latent_down + gate_inp (router) in one BF16 convert / GEMM group!
        const Dev* ws[2] = {&B.latent_down, &L.gate_inp};
        float* ys[2] = {xn_, rl_};
        lin_group(ws, ys, 2, shortcut_, n);
        if (prof_.on) prof_.ffn_in += prof_sync(st_) - tf0;
        return;
    }
    lin(B.latent_down, shortcut_, xn_, n);
    if (prof_.on) prof_.ffn_in += prof_sync(st_) - tf0;
    kernels::native_quantize_q8_1(xn_, xq_, moe_latent_ * n, 1, st_);
    dbg("ffn_in", il, xn_, moe_latent_);
    moe_router(L, n);
}

void NemoChonk::router_scores(const Layer& L, int n) {
    // When batched(L, n), layer_head() already fused gate_inp with latent_down in lin_group!
    if (batched(L, n)) return;
    // Router reads pre-attention shortcut_ [n, 3072], NOT latent xn_ [n, 768]!
    lin(L.gate_inp, shortcut_, rl_, n);
}

void NemoChonk::moe_shared(const Layer& L, int il, int n) {
    const double tp = prof_.on ? prof_sync(st_) : 0.0;
    // Zero fo_ [n, moe_latent_] for routed expert accumulation while computing BF16 shared expert into sh_out_!
    zero_vram(fo_, (size_t) n * (size_t) moe_latent_ * sizeof(float));
    lin(L.sh_up, cur_, u_, n);
    relu_sqr_clamp(u_, h_, (int64_t) n * n_ff_shexp_, relu_sqr_clamp_, st_);
    lin(L.sh_down, h_, sh_out_, n);
    // Apply 3-stream hyper-connection mix + shared expert write directly into r_ now (algebraically identical to
    // combining with routed_out in layer_tail, and eliminates 100% of tail_carry PCIe traffic in primo_round_major!).
    const Block& B = blocks_[(size_t) il];
    if (!B.draft_blk) nc::hc_write3(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), sh_out_, n_embd_, n, st_);
    if (prof_.on) prof_.tail += prof_sync(st_) - tp;
}

void NemoChonk::layer_tail(Layer& L, int il, int n) {
    (void) L;
    const double tp = prof_.on ? prof_sync(st_) : 0.0;
    Block& B = blocks_[(size_t) il];
    // fo_ holds weighted sum of routed experts in latent space [n, 768]
    rms_norm(fo_, fp(B.routed_norm), rlat_, moe_latent_, n, rms_eps_, st_);
    lin(B.latent_up, rlat_, ao_, n);
    // Add routed expert contribution to r_ (mix + shared already applied in moe_shared!)
    nc::hc_add_write3(r_, fp(B.hc_ffn_write), ao_, n_embd_, n, st_);
    if (prof_.on) prof_.tail += prof_sync(st_) - tp;
}

void NemoChonk::output_rows(int first, int rows, float* h) {
    nc::hc_read_norm3(r_ + (size_t) first * kHc * n_embd_, fp(hc_head_read_), fp(out_norm_), h,
                      n_embd_, rows, rms_eps_, st_);
}

void NemoChonk::route(int il, const float* logits, int32_t token, int* ids, float* w, float* probs,
                      const CacheBias* cb) const {
    (void) token;
    const Block& B = blocks_[(size_t) il];
    const bool use_cb = cb && cb->bias > 0.f && cb->slots;
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        const float lg = logits[e];
        const float p = 1.0f / (1.0f + std::exp(-lg));
        probs[e] = p;
        const float cb_add = (use_cb && cb->slots[e]) ? cb->bias : 0.f;
        if (router_bias_on_logits_) {
            pick[e] = lg + B.probs_b[(size_t) e] + cb_add;
        } else {
            const float ps = cb_add > 0.f ? (1.0f / (1.0f + std::exp(-(lg + cb_add)))) : p;
            pick[e] = ps + B.probs_b[(size_t) e];
        }
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.f) w[k] *= w_scale_;
    }
}

bool NemoChonk::route_card(int il, int n, int32_t* ids, float* w) {
    const Block& B = blocks_[(size_t) il];
    const int gate = router_bias_on_logits_ ? 3 : 1;
    route_rows(rl_, n_expert_, n_used_, n, gate, 1.f, fp(B.probs_b_dev), nullptr, w_norm_, w_scale_, ids, w, st_);
    return true;
}

void NemoChonk::save_layer(int il, int64_t pos, uint8_t* dst) {
    (void) pos;
    const Block& B = blocks_[(size_t) il];
    if (!B.recr || !B.past) return;
    const size_t n_floats = (size_t) 3 * conv_dim_ + (size_t) ssm_heads_ * ssm_v_dim_ * ssm_d_state_;
    ck(cudaMemcpy(dst + (size_t) (B.past - state_) * sizeof(float), B.past, n_floats * sizeof(float),
                  cudaMemcpyDeviceToHost),
       "nemochonk save_layer");
}

size_t NemoChonk::card_row_bytes() const {
    const KvFmt f = opt_.kv_format;
    const size_t k_b = kv_blocks(f) ? code_row(kv_keys_q4(f)) + scale_row() : (size_t) head_dim_ * sizeof(uint16_t);
    const size_t v_b = kv_blocks(f) ? code_row(kv_values_q4(f)) + scale_row() : (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_b = (size_t) idx_dim_ * sizeof(uint16_t);
    size_t total = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (!runs(il) || blocks_[(size_t) il].recr) continue;
        total += k_b + v_b + idx_b;
    }
    return total;
}

void NemoChonk::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    const KvFmt f = opt_.kv_format;
    const bool blk_kv = kv_blocks(f);
    const size_t kc_b = code_row(kv_keys_q4(f)), vc_b = code_row(kv_values_q4(f)), sc_b = scale_row();
    const size_t kv_b = (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_b = (size_t) idx_dim_ * sizeof(uint16_t);
    auto pull = [&](const void* src, size_t row_b) {
        ck(cudaMemcpyAsync(dst, (const uint8_t*) src + (size_t) first * row_b, (size_t) n * row_b,
                           cudaMemcpyDeviceToHost, cs(st_)),
           "nemochonk save_rows");
        dst += (size_t) n * row_b;
    };
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.recr) continue;
        if (blk_kv) {
            pull(B.k_codes, kc_b);
            pull(B.k_scales, sc_b);
            pull(B.v_codes, vc_b);
            pull(B.v_scales, sc_b);
        } else {
            pull(B.keys, kv_b);
            pull(B.vals, kv_b);
        }
        pull(B.idx_keys, idx_b);
    }
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk save_rows");
}

void NemoChonk::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    const KvFmt f = opt_.kv_format;
    const bool blk_kv = kv_blocks(f);
    const size_t kc_b = code_row(kv_keys_q4(f)), vc_b = code_row(kv_values_q4(f)), sc_b = scale_row();
    const size_t kv_b = (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_b = (size_t) idx_dim_ * sizeof(uint16_t);
    const size_t skip = (size_t) (first - from);
    auto push = [&](void* dst, size_t row_b) {
        ck(cudaMemcpyAsync((uint8_t*) dst + (size_t) first * row_b, src + skip * row_b, (size_t) n * row_b,
                           cudaMemcpyHostToDevice, cs(st_)),
           "nemochonk load_rows");
        src += (size_t) count * row_b;
    };
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.recr) continue;
        if (blk_kv) {
            push(B.k_codes, kc_b);
            push(B.k_scales, sc_b);
            push(B.v_codes, vc_b);
            push(B.v_scales, sc_b);
        } else {
            push(B.keys, kv_b);
            push(B.vals, kv_b);
        }
        push(B.idx_keys, idx_b);
    }
    ck(cudaStreamSynchronize(cs(st_)), "nemochonk load_rows");
}

// ---- Embedded MTP Draft Layer (Block 40: MQA + Indexer + Latent Shortcut MoE) ----

void NemoChonk::block_attend(int64_t pos, int n) {
    // draft_input() placed attn_norm(x) into xn_ [n, n_embd_]
    run_mqa(blocks_[(size_t) n_layer_], xn_, pos, n);
}

void NemoChonk::block_rows(int64_t pos, int n) {
    Block& B = blocks_[(size_t) n_layer_];
    const Dev* ws[3] = {&B.wk, &B.wv, &B.idx_k};
    float* ys[3] = {k_, v_, ik_};
    lin_group(ws, ys, 3, xn_, n);
    store_mqa_kv(B, k_, v_, pos, n, nullptr);
    layer_norm(ik_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), ik_, idx_dim_, n, norm_eps_, st_);
    store_f16(ik_, B.idx_keys, idx_dim_, pos, n, st_);
}

void NemoChonk::draft_step(int32_t token, int i) {
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;
    // draft_input: e = rms_norm(embd, enorm), h = rms_norm(prev_h, hnorm), x = eh_proj * [e; h], xn_ = rms_norm(x, attn_norm)
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);

    tok_ = nullptr;
    bool all_in = false;
    if (L.moe && d_slots_ && !opt_.dump && !L.cpu_only && !L.slot.empty() && n_used_ <= card_rows()) {
        all_in = true;
        for (int e = 0; e < n_expert_; ++e)
            if (!L.slot[(size_t) e]) { all_in = false; break; }
    }

    if (!all_in && B.pre_exp_norm.p) {
        // Early-route overlap: pre_exp_norm(x) does not depend on MQA output (ao_). Compute latent_down + router
        // scores BEFORE block_attend and immediately start D2H transfer + event so block_attend + shared expert
        // execute on the GPU completely overlapped with CPU MXFP4 experts!
        rms_norm(x, fp(B.pre_exp_norm), shortcut_, n_embd_, 1, rms_eps_, st_);
        {
            const Dev* ws[2] = {&B.latent_down, &L.gate_inp};
            float* ys[2] = {rlat_, rl_};
            lin_group(ws, ys, 2, shortcut_, 1);
        }
        copy2(rl_, h_rl_, n_expert_, rlat_, h_x_, moe_latent_, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "draft router");
        block_attend(pos_ + i, 1);
        axpy(ao_, 1.f, x, n_embd_, true, st_);
        rms_norm(x, fp(L.ffn_norm), cur_, n_embd_, 1, rms_eps_, st_);
        moe_shared(L, n_layer_, 1);
        kernels::native_quantize_q8_1(rlat_, xq_, moe_latent_, 1, st_);
        if (moe(L, n_layer_, 1)) moe_add(1);
    } else {
        block_attend(pos_ + i, 1);

        // Pre-attention shortcut norm from x (before x += ao_!)
        if (B.pre_exp_norm.p) rms_norm(x, fp(B.pre_exp_norm), shortcut_, n_embd_, 1, rms_eps_, st_);
        axpy(ao_, 1.f, x, n_embd_, true, st_);
        rms_norm(x, fp(L.ffn_norm), cur_, n_embd_, 1, rms_eps_, st_);
        if (!B.pre_exp_norm.p)
            ck(cudaMemcpyAsync(shortcut_, cur_, (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)), "draft");

        // Latent projection + router scores in one fused multi-GEMV reading shortcut_ once!
        {
            const Dev* ws[2] = {&B.latent_down, &L.gate_inp};
            float* ys[2] = {xn_, rl_};
            lin_group(ws, ys, 2, shortcut_, 1);
        }
        kernels::native_quantize_q8_1(xn_, xq_, moe_latent_, 1, st_);

        bool draft_card = false;
        if (all_in) {
            if (h_slots_.size() != layers_.size() * (size_t) n_expert_)
                h_slots_.assign(layers_.size() * (size_t) n_expert_, nullptr);
            bool same = true;
            for (int e = 0; e < n_expert_; ++e)
                if (h_slots_[(size_t) n_layer_ * n_expert_ + e] != L.slot[(size_t) e]) { same = false; break; }
            if (!same) {
                std::copy(L.slot.begin(), L.slot.end(), h_slots_.begin() + (ptrdiff_t) n_layer_ * n_expert_);
                ck(cudaMemcpy(d_slots_ + (size_t) n_layer_ * n_expert_, L.slot.data(),
                              (size_t) n_expert_ * sizeof(void*), cudaMemcpyHostToDevice),
                   "draft expert slots");
            }
            moe_shared(L, n_layer_, 1);
            draft_card = moe_card(L, n_layer_, 1);
        }
        if (!draft_card) {
            copy2(rl_, h_rl_, n_expert_, xn_, h_x_, moe_latent_, st_);
            ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");
            moe_shared(L, n_layer_, 1);
            if (moe(L, n_layer_, 1)) moe_add(1);
        }
    }

    // Routed latent norm -> latent_up -> + shared -> + x -> shared_head_norm -> output head
    rms_norm(fo_, fp(B.routed_norm), rlat_, moe_latent_, 1, rms_eps_, st_);
    lin(B.latent_up, rlat_, ao_, 1);
    axpy(sh_out_, 1.f, ao_, n_embd_, true, st_);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);

    Dev head = output_;
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
}

}  // namespace strata::poly
