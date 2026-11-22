// src/poly/inkling2.hpp - Inkling 2 (llama.cpp architecture "inkling2"): Inkling 2 Mini.
//
// 24 layers, the middle twelve run three times: 48 places in the graph, each with caches of its own (this file's
// layers, in the order they run: 0-17, the core 6-17 twice more, then 18-23).  A layer's attention mixes earlier
// layers' outputs into its input (the depth mix), convolves its keys, values and output over the last tokens, has a
// bias by the distance to each key, a per-token sink and a sigmoid gate; the core's second and third passes steer
// their inputs with messages from the pass before.  The FFN is 128 routed experts, eight a token, with a SITU
// activation.  The reference for the math is llama.cpp's inkling2 graph, written out in inkling_ref.cpp.
//
// The NVFP4 experts (type 40) run on the card, from the expert cache like every family's; a type with no kernel
// there (BF16: layers 20-23 of Unsloth's Q8_K_XL) runs on the CPU.  A later pass's copy of a core layer computes
// with the first pass's experts (expert_layer()), so the cache holds each layer's experts once.  There is no window
// of guesses (the convolutions keep no snapshots) and nothing is recorded.
#pragma once

#include "engine.hpp"
#include "inkling2_kernels.hpp"

#include <cstdio>

namespace strata::poly {

class Inkling2 final : public Engine {
public:
    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    bool sees() const override { return true; }
    int64_t whole(int64_t at, int64_t m) const override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    size_t recurrent_floats() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return kStreams; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    int head_key(int il, int n) const override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override;
    void moe_shared(const Layer& L, int il, int n) override;
    void finish_logits(float* logits, int rows) override;
    bool picture_call(int n) const;
    int file_layer(int il) const override { return phys(il); }
    /// a later pass's copy of a core layer computes with the first pass's experts
    int expert_layer(int il) const override { return pass_of(il) > 0 ? phys(il) : il; }

private:
    // A token's row of r_: the residual, then the blocks the depth mix reads (the k-th layer of a block of
    // block_size_ pushes its input to stream 1 + k), then the bank a core pass reads its messages from: the
    // previous pass's last block and its output.  The fourth block's stream is the bank's first: it is pushed
    // after the passes.
    static constexpr int kStreams = 6;
    static constexpr int kCur = 0, kBank = 4, kBankOut = 5;

    struct Block {
        int ip = 0;      ///< the layer of the file
        int pass = -1;   ///< the core's pass it runs in; -1: before or after the core
        bool swa = true;
        int attn_nq = 0;   ///< the depth mix's queries for the attention's inputs: 0 (none), 1, or 3 (Q, K, V)
        int ext = 0;       ///< the rows of the bias by distance
        Dev wq, wk, wv, wo, wgate, wsink, wrel, wkcp, wvcp;
        Dev q_clip, rel_clip, rel_bias, k_conv, v_conv, attn_post_conv, ffn_post_conv;
        Dev attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, attn_res_query, ffn_res_query;
        Dev ctrl_down[4], ctrl_gain[4], ctrl_forget[4];   ///< the loop's controllers: Q, K, V, FFN
        float* msg_query = nullptr;                      ///< [4][n_embd] on the card: Q, K, V, FFN
        std::vector<float> probs_b;   ///< the bias the pick adds; empty: none
        std::vector<float> d_scale;   ///< each expert's down scale, folded into its weight; empty: none
        float* probs_b_dev = nullptr; ///< probs_b on the card (route_card()); null: none
        float* d_scale_dev = nullptr; ///< d_scale on the card (route_card()); null: none
        uint16_t* keys = nullptr;     ///< max_context * n_kv * head_dim, fp16
        uint16_t* vals = nullptr;
        float* hist = nullptr;        ///< in state_: the convolutions' last inputs, [n_conv - 1][hist_ch()]
    };

    int phys(int il) const;
    int pass_of(int il) const;
    int ref_slot(int il) const;   ///< llama.cpp's number for the layer, for the stage dumps
    int hist_ch() const { return 2 * n_kv_ * head_dim_ + 2 * n_embd_; }
    float* stream(int k) const { return r_ + (size_t) k * n_embd_; }
    int row() const { return kStreams * n_embd_; }
    /// The states the depth mix reads at layer ip: the blocks pushed before it (and by it, `with`), then the residual.
    ink::MixStates states(int ip, bool with, int first = 0) const;
    void control(float* x, const float* msg, const Block& B, int c, int n);
    void dump(const char* name, int il, const float* dev, int width, int stride, int n);

    std::vector<Block> blocks_;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0, n_conv_ = 0, n_rel_ = 0, ext_full_ = 0, swa_ = 0;
    int block_size_ = 0, core_start_ = 0, core_end_ = 0, passes_ = 0, rank_ = 0, n_phys_ = 0, n_real_ = 0;
    float qk_clip_ = 0, rel_clip_ = 0, log_floor_ = 0, log_alpha_ = 0, w_scale_ = 0, softcap_ = 0;
    std::vector<uint8_t> is_swa_;   ///< by the file's layer
    Dev tok_norm_, out_res_query_;

    // device scratch
    float *ain_ = nullptr, *mixo_ = nullptr, *msg_ = nullptr, *cat_ = nullptr, *cg_ = nullptr, *cgain_ = nullptr,
          *cforget_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *rr_ = nullptr, *gt_ = nullptr, *sk_ = nullptr,
          *dk_ = nullptr, *dv_ = nullptr, *att_ = nullptr, *xmix_ = nullptr, *score_ = nullptr;

    // STRATA_INK_DUMP=file,slot:slot:...,pos: the stages of llama.cpp's layers `slot` for the token at position
    // `pos`, in inkling_ref's dump format, each record named <stage>@<slot>
    std::FILE* dump_f_ = nullptr;
    std::vector<int> dump_slots_;
    int64_t dump_pos_ = -1;
    // the routing's records (route()): the slot whose layer runs a decode call of the dump's token, else -1
    mutable int route_dump_slot_ = -1;
    // STRATA_INK_ROUTE_CHECK: route_card() against route() on the same scores; the counts, printed at exit
    bool route_check_ = false;
    long long checked_rows_ = 0, pick_misses_ = 0, weight_misses_ = 0;
    float worst_weight_ = 0.f;
public:
    ~Inkling2() override;
protected:
    void dump_host(const char* name, int slot, const float* x, int n) const;
};

}  // namespace strata::poly
