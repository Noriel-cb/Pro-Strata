// src/poly/nemochonk.hpp - Mistral 5 / NemoChonk (general.architecture = "nemochonk"):
//   - Static 3-stream hyper-connections (wide residual)
//   - Hybrid Gated DeltaProduct (GDP, r=3 Householder updates, d=128, v=64, h=24) + MQA Sparse Attention (DSA Lightning Indexer)
//   - Dense squared-ReLU (tanh-clamped at 16) FFN on outer layers, GDP-only on pure mixer layers,
//     and Latent Shortcut MoE (512 MXFP4 no-gate experts in 768-dim latent space + BF16 shared expert)
//   - Embedded MTP draft layer (block 40: MQA + Indexer + Latent Shortcut MoE)
//   - Vision input support (Pixtral mmproj via Engine::images())
#pragma once

#include "engine.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

class NemoChonk : public Engine {
protected:
    void begin_pass() override;
    void load_geometry() override;
    void load_layer(int il) override;
    void check_draft_block() override;
    size_t recurrent_floats() const override;
    void alloc_caches() override;
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override;
    bool sees() const override { return true; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void router_scores(const Layer& L, int n) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp,
               const CacheBias* cb = nullptr) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void block_attend(int64_t pos, int n) override;
    void block_rows(int64_t pos, int n) override;
    void draft_step(int32_t token, int i) override;
    int guess_vocab() const override { return 131072; }
    int head_key(int il, int n) const override;
    void shift_rows(ptrdiff_t by) override;
    bool save_layer_after_head() const override { return true; }
    bool shared_in_fo() const override { return false; }
    bool early_route_head(int il, int n) const override;
    void layer_pre_route(Layer& L, int il, int n) override;
    const float* router_input() const override { return shortcut_; }
    bool router_has_q8() const override { return false; }

private:
    struct Block {
        bool recr = false;
        bool has_ffn = false;
        bool has_moe = false;
        bool draft_blk = false;

        // Static 3-stream hyper-connection weights (trunk layers only)
        Dev hc_attn_read, hc_attn_write, hc_attn_mix;
        Dev hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        Dev hc_moe_read;

        // Shared projection names (used by both GDP and MQA)
        Dev wq, wk, wv, wo;

        // GDP-specific weights & recurrent state
        Dev wg, conv, ssm_alpha, ssm_beta, ssm_a, ssm_dt_b, ssm_norm;
        float* past = nullptr;   // [conv_dim, 3]
        float* s = nullptr;      // [ssm_heads, ssm_v_dim, ssm_d_state]

        // MQA + Lightning Indexer weights & caches
        Dev idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b;
        Dev idx_q_b, idx_k, idx_proj;
        uint16_t* keys = nullptr;       // fp16 K cache [max_ctx, head_dim]
        uint16_t* vals = nullptr;       // fp16 V cache [max_ctx, head_dim]
        int8_t* k_codes = nullptr;      // q8_0 / q4_0 K codes
        uint16_t* k_scales = nullptr;   // q8_0 / q4_0 K scales
        int8_t* v_codes = nullptr;      // q8_0 / q4_0 V codes
        uint16_t* v_scales = nullptr;   // q8_0 / q4_0 V scales
        uint16_t* idx_keys = nullptr;   // fp16 indexer K cache [max_ctx, idx_dim]

        // Dense FFN weights (blocks 0, 1, 38, 39)
        Dev ffn_up, ffn_down;

        // Latent Shortcut MoE extra weights
        Dev pre_exp_norm, latent_down, latent_up, routed_norm;
        Dev probs_b_dev;
        std::vector<float> probs_b;
    };

    void run_gdp(Block& B, int n);
    void run_mqa(Block& B, const float* x_in, int64_t pos, int n);
    void store_mqa_kv(Block& B, const float* k_in, const float* v_in, int64_t pos, int n, const long long* at);
    size_t code_row(bool q4) const { return q4 ? (size_t) head_dim_ / 2 : (size_t) head_dim_; }
    size_t scale_row() const { return (size_t) (head_dim_ / 32) * sizeof(uint16_t); }

    std::vector<Block> blocks_;
    std::vector<int> layer_ff_;
    std::vector<int> layer_ff_exp_;
    std::vector<int> layer_kv_heads_;

    Dev hc_head_read_;

    // Geometry
    int hc_mult_ = 3;
    int n_head_ = 0, head_dim_ = 0;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    float norm_eps_ = 1e-6f;
    int ssm_conv_ = 4, ssm_heads_ = 0, ssm_d_state_ = 0, ssm_d_inner_ = 0, ssm_v_dim_ = 0, ssm_r_ = 3;
    int conv_dim_ = 0;
    float ssm_decay_min_ = 0.f;
    int n_recr_ = 0;
    int moe_latent_ = 0;
    float w_scale_ = 1.f;
    bool w_norm_ = true;
    bool router_bias_on_logits_ = false;

    // Scratch (device)
    float* shortcut_ = nullptr;    // [rows, n_embd] pre-attention shortcut input for router + latent_down
    float* sh_out_ = nullptr;      // [rows, n_embd] shared expert output (carried across primo_round_major_layer)
    float* rlat_ = nullptr;        // [rows, moe_latent] normed routed latent
    float* gdp_q_ = nullptr;       // [rows, ssm_heads * ssm_d_state]
    float* gdp_k_ = nullptr;       // [rows, ssm_r * ssm_heads * ssm_d_state]
    float* gdp_v_ = nullptr;       // [rows, ssm_r * ssm_d_inner]
    float* gdp_mixed_ = nullptr;   // [rows, conv_dim]
    float* gdp_g_ = nullptr;       // [rows, ssm_d_inner]
    float* gdp_alpha_ = nullptr;   // [rows, ssm_heads]
    float* gdp_beta_ = nullptr;    // [rows, ssm_r * ssm_heads]
    float* gdp_out_ = nullptr;     // [rows, ssm_d_inner]
    float* q_ = nullptr;           // [rows, n_head * head_dim]
    float* k_ = nullptr;           // [rows, head_dim]
    float* v_ = nullptr;           // [rows, head_dim]
    float* att_ = nullptr;         // [rows, n_head * head_dim]
    float* iq_norm_ = nullptr;     // [rows, n_embd]
    float* iq_ = nullptr;          // [rows, idx_heads * idx_dim]
    float* ik_ = nullptr;          // [rows, idx_dim]
    float* iw_ = nullptr;          // [rows, idx_heads]
    float* score_ = nullptr;       // [score_rows, score_stride]
    int32_t* sel_ = nullptr;       // [rows, idx_top_k]
    int score_stride_ = 0;
    int score_rows_ = 0;
};

}  // namespace strata::poly
