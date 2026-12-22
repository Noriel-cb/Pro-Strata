// src/poly/inkling2.cpp - the layers of Inkling 2.  The reference for the math is llama.cpp's inkling2 graph
// (src/models/inkling2.cpp and inkling2-loop.cpp), written out in float32 in inkling_ref.cpp; the stage names of the
// dumps are that file's.
#include "inkling2.hpp"

#include "runtime.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr size_t kScoreFloats = size_t(16) << 20;   // the attention's scores of the tokens it takes at a time
constexpr int kNcMax = 8;                           // inkling2_kernels.cu's register window
constexpr float kMixEps = 1e-6f;                    // the depth mix's and the controllers' norms

// Mainline llama.cpp's names (arch inkling2_loop; convert_hf_to_gguf.py Inkling2LoopModel, PR 32694) for what
// Unsloth's looped layout calls otherwise: the converter maps the checkpoint's controllers.attn to the Q controller
// and controllers.mlp to the FFN's.
constexpr Names kMetaNames[] = {
    {"loop.core_start", {"loop.start", nullptr}},
    {"loop.core_end", {"loop.end", nullptr}},
    {"num_loops", {"loop.count", nullptr}},
};
constexpr Names kTensorNames[] = {
    {"loop_attn_down.weight", {"loop_q_ctrl_down.weight", nullptr}},
    {"loop_attn_gain.weight", {"loop_q_ctrl_gain.weight", nullptr}},
    {"loop_attn_forget.weight", {"loop_q_ctrl_forget.weight", nullptr}},
    {"loop_k_down.weight", {"loop_k_ctrl_down.weight", nullptr}},
    {"loop_k_gain.weight", {"loop_k_ctrl_gain.weight", nullptr}},
    {"loop_k_forget.weight", {"loop_k_ctrl_forget.weight", nullptr}},
    {"loop_v_down.weight", {"loop_v_ctrl_down.weight", nullptr}},
    {"loop_v_gain.weight", {"loop_v_ctrl_gain.weight", nullptr}},
    {"loop_v_forget.weight", {"loop_v_ctrl_forget.weight", nullptr}},
    {"loop_mlp_down.weight", {"loop_ffn_ctrl_down.weight", nullptr}},
    {"loop_mlp_gain.weight", {"loop_ffn_ctrl_gain.weight", nullptr}},
    {"loop_mlp_forget.weight", {"loop_ffn_ctrl_forget.weight", nullptr}},
};

}  // namespace

const Names* Inkling2::meta_alias(const char* key) const { return names_of(kMetaNames, key); }
const Names* Inkling2::tensor_alias(const char* name) const { return names_of(kTensorNames, name); }

// The layers in the order they run: [0, core_end), the core again for each later pass, then [core_end, n_phys).
int Inkling2::phys(int il) const {
    const int core = core_end_ - core_start_, loops = (passes_ - 1) * core;
    if (il < core_end_) return il;
    if (il < core_end_ + loops) return core_start_ + (il - core_end_) % core;
    return il - loops;
}

int Inkling2::pass_of(int il) const {
    const int core = core_end_ - core_start_, loops = (passes_ - 1) * core;
    if (il < core_start_) return -1;
    if (il < core_end_) return 0;
    if (il < core_end_ + loops) return 1 + (il - core_end_) / core;
    return -1;
}

// llama.cpp numbers a later pass's layers after the file's: n_phys + (pass - 1) * core + (ip - core_start).
int Inkling2::ref_slot(int il) const {
    const int p = pass_of(il), ip = phys(il);
    return p >= 1 ? n_phys_ + (p - 1) * (core_end_ - core_start_) + (ip - core_start_) : ip;
}

void Inkling2::begin_pass() { blocks_.assign(layers_.size(), Block{}); }

void Inkling2::load_geometry() {
    // --draft-model is a standalone DFlash/DSpark model here, not an extra block of Inkling 2
    std::unique_ptr<Shards> other = std::move(dg_);
    load_shape();
    auto need = [](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("unsupported model: " + what);
    };
    const std::string arch = gg_->get("general.architecture")->s;
    mainline_ = arch == "inkling2_loop";
    auto num = [&](const char* key) {
        const MetaValue* v = meta_in(*gg_, key);
        need(v && v->is_num(), "no " + arch + "." + key);
        return v->num();
    };
    // The loop first: in mainline's layout block_count counts the file's layers once, so the layers as they run
    // (n_layer_) come from the loop.  In Unsloth's, block_count is already the layers as they run.
    core_start_ = (int) num("loop.core_start");
    core_end_ = (int) num("loop.core_end");
    passes_ = (int) num("num_loops");
    rank_ = (int) num("loop.gate_rank");
    if (mainline_) {
        const MetaValue* varying = meta_in(*gg_, "loop.varying");
        need(!varying || (varying->is_num() && varying->num() == 0),
             arch + ".loop.varying: a loop whose passes vary, which this engine does not run");
        need(passes_ >= 1 && core_start_ >= 0 && core_start_ < core_end_ && core_end_ <= n_layer_, "bad loop shape");
        n_phys_ = n_layer_;
        n_layer_ = n_phys_ + (passes_ - 1) * (core_end_ - core_start_);
    } else {
        n_phys_ = n_layer_ - (passes_ - 1) * (core_end_ - core_start_);
    }
    need(passes_ >= 1 && core_start_ >= 0 && core_start_ < core_end_ && core_end_ <= n_phys_ && rank_ > 0,
         "bad loop shape");
    // the per-layer lists: one value a file layer in mainline's layout, one a layer as it runs in Unsloth's
    const int n_list = mainline_ ? n_phys_ : n_layer_;
    auto list = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = meta_in(*gg_, key);
        need(v && v->type == MetaType::ARRAY && (int) v->items.size() == n_list,
             arch + "." + key + " is not a list of block_count values");
        return *v;
    };
    const MetaValue& heads = list("attention.head_count");
    const MetaValue& kv = list("attention.head_count_kv");
    const MetaValue& pattern = list("attention.sliding_window_pattern");
    n_head_ = (int) heads.items[0].u;
    n_kv_ = (int) kv.items[0].u;
    for (int i = 0; i < n_list; ++i)
        need((int) heads.items[(size_t) i].u == n_head_ && (int) kv.items[(size_t) i].u == n_kv_,
             "the layers have different heads");
    head_dim_ = (int) num("attention.key_length");
    need((int) num("attention.value_length") == head_dim_ && head_dim_ % 32 == 0 && head_dim_ <= 1024,
         "bad attention.key_length");
    need(n_kv_ > 0 && n_head_ % n_kv_ == 0, "bad head counts");
    n_conv_ = (int) num("shortconv.l_cache");
    need(n_conv_ >= 2 && n_conv_ <= kNcMax, "shortconv.l_cache is not 2 to 8");
    n_rel_ = (int) num("attention.relative_length");
    ext_full_ = (int) num("attention.relative_extent");
    swa_ = (int) num("attention.sliding_window");
    need(n_rel_ > 0 && ext_full_ > 0 && swa_ > 0, "bad relative attention");
    block_size_ = (int) num("attn_res.block_size");
    // The streams (kStreams): the blocks are pushed by layers 0, b, 2b, 3b, the core starts and ends on a block's
    // first layer, and one block is pushed inside the core after its first: that one and the pass's output are what
    // the next pass reads its messages from.
    need(block_size_ > 0 && core_start_ % block_size_ == 0 && core_end_ % block_size_ == 0 &&
             (n_phys_ + block_size_ - 1) / block_size_ <= kBank &&
             (core_end_ - core_start_ + block_size_ - 1) / block_size_ == 2,
         "a depth-mix layout this engine does not keep");
    n_real_ = (int) num("vocab_size_unpadded");
    need(n_real_ > 0 && n_real_ <= n_vocab_, "bad vocab_size_unpadded");
    qk_clip_ = (float) num("attention.qk_clip");
    rel_clip_ = (float) num("attention.relative_clip");
    log_floor_ = (float) num("attention.log_scale_floor");
    log_alpha_ = (float) num("attention.log_scale_alpha");
    w_scale_ = (float) num("expert_weights_scale");
    softcap_ = (float) num("final_logit_softcapping");
    // the pattern is by llama.cpp's slot: the file's layers first, then the later passes' (ref_slot()); mainline's
    // lists only the file's layers, a later pass's copy being its core layer
    is_swa_.assign((size_t) n_phys_, 1);
    for (int i = 0; i < n_phys_; ++i) is_swa_[(size_t) i] = pattern.items[(size_t) i].u != 0;
    for (int i = n_phys_; i < n_list; ++i) {
        const int ip = core_start_ + (i - n_phys_) % (core_end_ - core_start_);
        need((pattern.items[(size_t) i].u != 0) == (is_swa_[(size_t) ip] != 0), "the window pattern differs between passes");
    }
    // --kv: the formats kv_rules.hpp lists for Inkling 2 (Engine::open refused the others), each side in blocks of 32
    switch (opt_.kv_format) {
    case KvFmt::kAuto:
    case KvFmt::kFp16: kfmt_ = vfmt_ = ink::kF16; break;
    case KvFmt::kQ8_0: kfmt_ = vfmt_ = ink::kQ8; break;
    case KvFmt::kQ4_0: kfmt_ = vfmt_ = ink::kQ4; break;
    case KvFmt::kK8V4: kfmt_ = ink::kQ8, vfmt_ = ink::kQ4; break;
    default: throw std::runtime_error(std::string("inkling2: --kv ") + kv_name(opt_.kv_format) + " is not kept");
    }
    // (heads of a multiple of 32 values, required above, keep a head's values in whole blocks)
    if (kfmt_ != ink::kF16 || vfmt_ != ink::kF16)
        std::fprintf(stderr, "strata-poly: Inkling 2's attention caches (KV cache): keys %s, values %s, %zu bytes a "
                             "token a layer (fp16: %zu)\n",
                     kfmt_ == ink::kQ8 ? "q8_0" : "q4_0", vfmt_ == ink::kQ8 ? "q8_0" : "q4_0",
                     code_row(kfmt_) + scale_row(kfmt_) + code_row(vfmt_) + scale_row(vfmt_),
                     2 * code_row(ink::kF16));
    // the experts' SITU, with each expert's gate|up scale (Layer::gu_scale), on the CPU (cpu_experts)
    situ_.beta = (float) num("activation.situ_beta");
    situ_.linear_beta = (float) num("activation.situ_linear_beta");
    situ_on_ = true;
    card_partial_ = true;   // the BF16 layers' experts stay on the CPU; the NVFP4 layers may route on the card
    // The dense weights are BF16 (3 GB, and the 883 MB output head): a token reads them all, a warp a row
    bf16_warp_ = true;
    route_check_ = std::getenv("STRATA_INK_ROUTE_CHECK") != nullptr;
    clamp_exp_.assign((size_t) n_layer_ + 1, INFINITY);
    clamp_shexp_ = clamp_exp_;
    if (other && opt_.draft && opt_.window != 1) {
        dg_ = std::move(other);
        load_dspark_shape();
        block_ = dg_.get();
        dspark_on_ = true;
        draft_ = true;
        opt_.window = std::min(opt_.window, ds_block_size_);
    } else {
        opt_.window = 1;
    }
}

void Inkling2::load_dspark_shape() {
    const Shards& g = *dg_;
    const std::string file = opt_.draft_model;
    auto need = [&](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error(file + " is not a DFlash/DSpark draft model for Inkling 2: " + what);
    };
    const MetaValue* arch = g.get("general.architecture");
    need(arch && arch->s == "dflash",
         "its architecture is " + (arch ? "'" + arch->s + "'" : std::string("missing")) + ", not 'dflash'");
    auto must = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = meta_in(g, key);
        need(v != nullptr, std::string("no dflash.") + key);
        return *v;
    };
    ds_layers_ = (int) must("block_count").num();
    need((int) must("embedding_length").num() == n_embd_, "embedding_length does not match target model");
    ds_ff_ = (int) must("feed_forward_length").num();
    ds_head_ = (int) must("attention.head_count").num();
    ds_kv_ = (int) must("attention.head_count_kv").num();
    ds_dim_ = (int) must("attention.key_length").num();
    need((int) must("attention.value_length").num() == ds_dim_, "key_length != value_length");
    ds_rot_ = (int) must("rope.dimension_count").num();
    const float freq_base = (float) must("rope.freq_base").num();
    ds_theta_scale_ = std::pow(freq_base, -2.f / (float) ds_rot_);
    ds_eps_ = (float) must("attention.layer_norm_rms_epsilon").num();
    ds_swa_win_ = (int) must("attention.sliding_window").num();
    ds_block_size_ = (int) must("block_size").num();
    need(ds_layers_ > 0 && ds_layers_ <= 16 && ds_ff_ > 0 && ds_head_ > 0 && ds_kv_ > 0 &&
             ds_head_ % ds_kv_ == 0 && ds_dim_ > 0 && ds_dim_ % 32 == 0 && ds_rot_ > 0 && ds_rot_ <= ds_dim_ &&
             ds_block_size_ >= 2 && ds_block_size_ <= 8,
         "unsupported DFlash shape");
    // ink::dflash_attend holds a head in registers: at most 256 values (refused here, not at the first draft)
    need(ds_dim_ <= 256, "attention.key_length " + std::to_string(ds_dim_) + " is over 256");
    const MetaValue& tl = must("target_layers");
    need(tl.type == MetaType::ARRAY && tl.items.size() == 4, "dflash.target_layers must have 4 entries");
    for (int k = 0; k < 4; ++k) {
        const int idx = (int) tl.items[(size_t) k].num() - 1;   // 1-indexed in GGUF -> 0-indexed logical layer
        need(idx >= 0 && idx < n_layer_, "target_layers entry out of range");
        ds_target_[k] = idx;
    }
    const MetaValue& pat = must("attention.sliding_window_pattern");
    need(pat.type == MetaType::ARRAY && (int) pat.items.size() == ds_layers_, "bad sliding_window_pattern");
    ds_blocks_.assign((size_t) ds_layers_, DSparkLayer{});
    for (int l = 0; l < ds_layers_; ++l) ds_blocks_[(size_t) l].swa = pat.items[(size_t) l].num() != 0;
    // a window of 0 would attend over every position, which is not the model
    for (const DSparkLayer& D : ds_blocks_)
        need(!D.swa || ds_swa_win_ > 0, "a sliding-window layer, and attention.sliding_window is not over 0");

    const MetaValue* has_m = meta_in(g, "has_markov_context");
    ds_has_markov_ = has_m && has_m->num() != 0 && g.find("markov_w1.weight") != nullptr;
    if (ds_has_markov_) {
        const TensorInfo* w1 = g.find("markov_w1.weight");
        need(w1 && w1->shape.size() == 2 && (int) w1->shape[1] == n_real_,
             "markov_w1.weight shape does not match vocab_size_unpadded");
        ds_rank_ = (int) w1->shape[0];
        need(ds_rank_ > 0 && ds_rank_ % 32 == 0, "bad markov rank");
    }
}

void Inkling2::load_drafter() {
    if (!dspark_on_) return;
    const Shards& g = *dg_;
    auto up = [&](const std::string& name, int64_t a, int64_t b, Want w) { return upload(g.find(name), name, a, b, w); };
    ds_tok_norm_ = up("token_embd_norm.weight", n_embd_, 1, kF32);
    ds_mask_embd_ = up("mask_embd.weight", n_embd_, ds_block_size_ - 1, kF32);
    ds_out_norm_ = up("output_norm.weight", n_embd_, 1, kF32);
    if (ds_has_markov_) {
        // The Markov head's matrices are only ever multiplied a row at a time: they do not size lin()'s scratch for
        // a prompt batch's BF16 matrices (wf_), which would cost a 200K-vocabulary table's floats in VRAM.
        const size_t keep_bf16 = bf16_max_;
        ds_markov_ctx_mix_ = up("markov_ctx_mix.weight", 4, 1, kF32);
        if (g.find("markov_ctx_norm.weight")) ds_markov_ctx_norm_ = up("markov_ctx_norm.weight", n_embd_, 1, kF32);
        // a row a token, read by dspark_pack_z() as BF16: kFloatMat keeps BF16 and converts any other type but F32
        ds_markov_w1_ = up("markov_w1.weight", ds_rank_, n_real_, kFloatMat);
        if (ds_markov_w1_.type != kTypeBF16)
            throw std::runtime_error(opt_.draft_model + ": markov_w1.weight is F32; this engine reads it as BF16");
        ds_joint_proj_ = up("joint_proj.weight", (int64_t) 2 * ds_rank_ + 2 * n_embd_, (int64_t) 3 * ds_rank_, kAnyMat);
        ds_joint_bias_ = up("joint_proj.bias", (int64_t) 3 * ds_rank_, 1, kF32);
        ds_markov_w2_ = up("markov_w2.weight", ds_rank_, n_real_, kAnyMat);
        ds_markov_w2_bias_ = up("markov_w2.bias", n_real_, 1, kF32);
        bf16_max_ = keep_bf16;
    }
    const int qd = ds_head_ * ds_dim_, kvd = ds_kv_ * ds_dim_;
    for (int l = 0; l < ds_layers_; ++l) {
        DSparkLayer& D = ds_blocks_[(size_t) l];
        auto f32 = [&](const char* n, int64_t a) { return up(blk(l, n), a, 1, kF32); };
        auto mat = [&](const char* n, int64_t a, int64_t b) { return up(blk(l, n), a, b, kAnyMat); };
        D.ctx_mix = f32("ctx_mix.weight", 4);
        D.ctx_norm = f32("ctx_norm.weight", n_embd_);
        D.attn_norm = f32("attn_norm.weight", n_embd_);
        D.wq = mat("attn_q.weight", n_embd_, qd);
        D.q_norm = f32("attn_q_norm.weight", ds_dim_);
        D.wk = mat("attn_k.weight", n_embd_, kvd);
        D.k_norm = f32("attn_k_norm.weight", ds_dim_);
        D.wv = mat("attn_v.weight", n_embd_, kvd);
        D.wk_ctx = mat("attn_k_ctx.weight", n_embd_, kvd);
        D.k_ctx_norm = f32("attn_k_ctx_norm.weight", ds_dim_);
        D.wv_ctx = mat("attn_v_ctx.weight", n_embd_, kvd);
        D.wo = mat("attn_output.weight", qd, n_embd_);
        D.ffn_norm = f32("ffn_norm.weight", n_embd_);
        D.ffn_gate = mat("ffn_gate.weight", n_embd_, ds_ff_);
        D.ffn_up = mat("ffn_up.weight", n_embd_, ds_ff_);
        D.ffn_down = mat("ffn_down.weight", ds_ff_, n_embd_);
    }
}

void Inkling2::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    B.ip = phys(il);
    B.pass = pass_of(il);
    B.swa = is_swa_[(size_t) B.ip] != 0;
    // Every layer (including DSpark's 4 target layers, which store into ds_h4_ at `at_`) can be captured into
    // CUDA Graphs unless STRATA_INK_DUMP inspects intermediate tensors on the host.
    L.fixed = std::getenv("STRATA_INK_DUMP") == nullptr;
    auto has = [&](const char* n) { return tensor(il, n) != nullptr; };
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) { return upload(tensor(il, n), blk(B.ip, n), a, b, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(B.ip, n), a, b, kAnyMat); };
    const int qd = n_head_ * head_dim_, kvd = n_kv_ * head_dim_;
    if (il == 0) {
        auto global = [&](const char* n) { return upload(gg_->find(n), n, n_embd_, 1, kF32); };
        tok_norm_ = global("token_embd_norm.weight");
        out_res_query_ = global("output_res_query.weight");
    }
    B.wq = mat("attn_q.weight", n_embd_, qd);
    B.wk = mat("attn_k.weight", n_embd_, kvd);
    B.wv = mat("attn_v.weight", n_embd_, kvd);
    B.wo = mat("attn_output.weight", qd, n_embd_);
    B.wgate = mat("attn_gate.weight", n_embd_, qd);
    B.wsink = mat("attn_sink_proj.weight", n_embd_, n_head_);
    B.wrel = mat("attn_rel.weight", n_embd_, (int64_t) n_head_ * n_rel_);
    B.q_clip = f32("attn_q_clip.weight", head_dim_, n_head_);
    B.rel_clip = f32("attn_rel_clip.weight", n_rel_, n_head_);
    B.ext = B.swa ? swa_ : ext_full_;
    B.rel_bias = f32("attn_rel_bias.weight", n_rel_, B.ext);
    B.k_conv = f32("attn_k_conv.weight", n_conv_, kvd);
    B.v_conv = f32("attn_v_conv.weight", n_conv_, kvd);
    B.attn_post_conv = f32("attn_post_conv.weight", n_conv_, n_embd_);
    B.ffn_post_conv = f32("ffn_post_conv.weight", n_conv_, n_embd_);
    if (B.swa) {
        B.attn_norm = f32("attn_norm.weight", n_embd_);
    } else {
        B.q_inp_norm = f32("attn_q_inp_norm.weight", n_embd_);
        B.k_inp_norm = f32("attn_k_inp_norm.weight", n_embd_);
        B.v_inp_norm = f32("attn_v_inp_norm.weight", n_embd_);
        B.wkcp = mat("attn_k_conv_proj.weight", n_embd_, (int64_t) n_kv_ * n_conv_);
        B.wvcp = mat("attn_v_conv_proj.weight", n_embd_, (int64_t) n_kv_ * n_conv_);
    }
    if (has("attn_res_query.weight")) {
        B.attn_nq = B.swa ? 1 : 3;
        B.attn_res_query = f32("attn_res_query.weight", n_embd_, B.attn_nq);
    }
    B.ffn_res_query = f32("ffn_res_query.weight", n_embd_);
    L.ffn_norm = f32("ffn_norm.weight", n_embd_);

    if (B.pass >= 1) {   // a later pass of the core: its controllers and its message queries
        static const char* const kCtrl[4] = {"attn", "k", "v", "mlp"};
        for (int c = 0; c < 4; ++c) {
            const std::string p = std::string("loop_") + kCtrl[c];
            B.ctrl_down[c] = mat((p + "_down.weight").c_str(), 2 * n_embd_, rank_);
            B.ctrl_gain[c] = mat((p + "_gain.weight").c_str(), rank_, n_embd_);
            B.ctrl_forget[c] = mat((p + "_forget.weight").c_str(), rank_, n_embd_);
        }
        // the converter's order: layer j of the core asks with Q = q[2j], K = kv[2j], V = kv[2j + 1], FFN = q[2j + 1];
        // mainline's converter stores those four rows, in that order, as the core layer's own loop_msg_query
        if (dense_ && mainline_) {
            const TensorInfo* t = tensor(il, "loop_msg_query.weight");
            if (!t || t->type != kTypeF32 || t->shape.size() != 2 || (int64_t) t->shape[0] != n_embd_ ||
                t->shape[1] != 4 || home(*t).payload(*t) != (size_t) 4 * n_embd_ * sizeof(float))
                throw std::runtime_error(blk(B.ip, "loop_msg_query.weight") + " is " + (t ? shape_of(*t) : "missing") +
                                         ", expected F32 [" + std::to_string(n_embd_) + ", 4]");
            B.msg_query = (float*) dmalloc((size_t) 4 * n_embd_ * sizeof(float), "the loop's message queries");
            h2d(B.msg_query, home(*t).data(*t), (size_t) 4 * n_embd_ * sizeof(float));
        } else if (dense_) {
            const TensorInfo* q = gg_->find("loop_res_query.weight");
            const TensorInfo* kvq = gg_->find("loop_kv_res_query.weight");
            const int rows = 2 * (core_end_ - core_start_);
            for (const TensorInfo* t : {q, kvq})
                if (!t || t->type != kTypeF32 || t->elements() != (uint64_t) rows * n_embd_)
                    throw std::runtime_error(std::string(t ? t->name : "loop_res_query.weight") + " is not F32 [" +
                                             std::to_string(n_embd_) + ", " + std::to_string(rows) + "]");
            const int j = B.ip - core_start_;
            const float* src[4] = {(const float*) home(*q).data(*q) + (size_t) 2 * j * n_embd_,
                                   (const float*) home(*kvq).data(*kvq) + (size_t) 2 * j * n_embd_,
                                   (const float*) home(*kvq).data(*kvq) + (size_t) (2 * j + 1) * n_embd_,
                                   (const float*) home(*q).data(*q) + (size_t) (2 * j + 1) * n_embd_};
            std::vector<float> h((size_t) 4 * n_embd_);
            for (int c = 0; c < 4; ++c) std::memcpy(h.data() + (size_t) c * n_embd_, src[c], n_embd_ * sizeof(float));
            B.msg_query = (float*) dmalloc(h.size() * sizeof(float), "the loop's message queries");
            h2d(B.msg_query, h.data(), h.size() * sizeof(float));
        }
    }

    load_moe(il, false);
    // NVFP4 experts go to the card (iq_mmvq; SITU with each expert's scale, ink::situ_rows); a type without
    // a kernel there (BF16, layers 20-23 of the Q8_K_XL file) stays on the CPU
    nvfp4_experts_ = true;
    L.cpu_only = !card_expert_type((int) L.gu_type) || !card_expert_type((int) L.u_type) ||
                 !card_expert_type((int) L.d_type);
    auto host_floats = [&](const char* n, std::vector<float>& dst) {
        const TensorInfo* t = tensor(il, n);
        if (!t) return;
        if (t->type != kTypeF32 || (int64_t) t->elements() != n_expert_ ||
            home(*t).payload(*t) != (size_t) n_expert_ * sizeof(float))
            throw std::runtime_error(t->name + " is " + shape_of(*t) + ", expected F32 [" +
                                     std::to_string(n_expert_) + "]");
        dst.resize((size_t) n_expert_);
        std::memcpy(dst.data(), home(*t).data(*t), (size_t) n_expert_ * sizeof(float));
    };
    host_floats("exp_probs_b.bias", B.probs_b);
    host_floats("ffn_down_exps.scale", B.d_scale);
    host_floats("ffn_gate_up_exps.scale", L.gu_scale);
    // the same on the card: route_card()'s bias and down scales, moe_card()'s gate|up scales
    auto dev_floats = [&](const std::vector<float>& v, const char* what) -> float* {
        if (v.empty()) return nullptr;
        auto* d = (float*) dmalloc(v.size() * sizeof(float), what);
        h2d(d, v.data(), v.size() * sizeof(float));
        return d;
    };
    B.probs_b_dev = dev_floats(B.probs_b, "the router's pick bias");
    B.d_scale_dev = dev_floats(B.d_scale, "the experts' down scales");
    if (owns_experts((size_t) il)) L.gu_scale_dev = dev_floats(L.gu_scale, "the experts' gate|up scales");
    for (const char* other : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_exps.scale", "ffn_up_exps.scale"})
        if (has(other)) throw std::runtime_error(blk(B.ip, other) + ": this engine takes the experts' gate and up in one");
    // a later pass's copy computes with the first pass's experts (expert_layer()), which must be the same
    // ones: the same file layer, types, sizes, bytes in the mapping and scales
    if (const int owner = expert_layer(il); owner != il) {
        const Layer& O = layers_[(size_t) owner];
        if (owner > il || file_layer(owner) != file_layer(il) || !O.moe || O.gu_type != L.gu_type ||
            O.u_type != L.u_type || O.d_type != L.d_type || O.gu_bytes != L.gu_bytes || O.u_bytes != L.u_bytes ||
            O.d_bytes != L.d_bytes || O.gu_stride != L.gu_stride || O.u_stride != L.u_stride ||
            O.exp_gate != L.exp_gate || O.exp_up != L.exp_up || O.exp_down != L.exp_down ||
            O.gu_scale != L.gu_scale || O.cpu_only != L.cpu_only)
            throw std::logic_error("inkling2: layer " + std::to_string(il) + " does not have layer " +
                                   std::to_string(owner) + "'s experts");
    }
}

size_t Inkling2::recurrent_floats() const { return (size_t) n_layer_ * (n_conv_ - 1) * hist_ch(); }

int Inkling2::widest() const {
    const int ds_w = dspark_on_ ? std::max({ds_ff_, ds_head_ * ds_dim_, 2 * ds_rank_ + 2 * n_embd_}) : 0;
    return std::max({n_head_ * head_dim_, 2 * n_embd_, ds_w});
}

size_t Inkling2::code_row(int fmt) const {
    const size_t n = (size_t) n_kv_ * head_dim_;
    return fmt == ink::kQ8 ? n : fmt == ink::kQ4 ? n / 2 : n * sizeof(uint16_t);
}

size_t Inkling2::scale_row(int fmt) const {
    return fmt == ink::kF16 ? 0 : (size_t) n_kv_ * head_dim_ / 32 * sizeof(uint16_t);
}

void Inkling2::store_side(const float* x, void* code, uint16_t* scale, int fmt, const long long* at, int rows,
                          int ring) {
    const int n = n_kv_ * head_dim_;
    if (fmt == ink::kQ8) {
        if (at) return store_q8_at(x, (int8_t*) code, scale, n, at, rows, ring, st_);
        if (!ring) return store_q8(x, (int8_t*) code, scale, n, pos_, rows, st_);
        const int r0 = (int) (pos_ % ring), head = std::min(rows, ring - r0);
        store_q8(x, (int8_t*) code, scale, n, r0, head, st_);
        if (head < rows) store_q8(x + (size_t) head * n, (int8_t*) code, scale, n, 0, rows - head, st_);
    } else if (fmt == ink::kQ4) {
        if (at) return store_q4_at(x, (uint8_t*) code, scale, n, at, rows, ring, st_);
        if (!ring) return store_q4(x, (uint8_t*) code, scale, n, pos_, rows, st_);
        const int r0 = (int) (pos_ % ring), head = std::min(rows, ring - r0);
        store_q4(x, (uint8_t*) code, scale, n, r0, head, st_);
        if (head < rows) store_q4(x + (size_t) head * n, (uint8_t*) code, scale, n, 0, rows - head, st_);
    } else {
        if (at) return store_f16_at(x, (uint16_t*) code, n, at, rows, ring, st_);
        if (!ring) return store_f16(x, (uint16_t*) code, n, pos_, rows, st_);
        const int r0 = (int) (pos_ % ring), head = std::min(rows, ring - r0);
        store_f16(x, (uint16_t*) code, n, r0, head, st_);
        if (head < rows) store_f16(x + (size_t) head * n, (uint16_t*) code, n, 0, rows - head, st_);
    }
}

int Inkling2::sides(const Block& B, void* buf[4], size_t bytes[4]) const {
    int k = 0;
    const auto add = [&](void* p, size_t b) {
        if (p && b) buf[k] = p, bytes[k++] = b;
    };
    add(B.keys, code_row(kfmt_));
    add(B.kscale, scale_row(kfmt_));
    add(B.vals, code_row(vfmt_));
    add(B.vscale, scale_row(vfmt_));
    return k;
}

// The drafter's full-context rows, one a position like the full target layers' caches.  SWA drafter layers and the
// 1-row ds_h4_ ring live in extra_bytes() (saved/restored with state).
int Inkling2::ds_sides(void* buf[kDsSidesMax], size_t bytes[kDsSidesMax]) const {
    if (!dspark_on_ || !ds_h4_) return 0;
    int k = 0;
    const size_t ds_row = (size_t) ds_kv_ * (size_t) ds_dim_ * sizeof(uint16_t);
    for (const DSparkLayer& D : ds_blocks_) {
        if (D.swa) continue;
        buf[k] = D.k_ctx, bytes[k++] = ds_row;
        buf[k] = D.v_ctx, bytes[k++] = ds_row;
    }
    return k;
}

void Inkling2::alloc_caches() {
    ring_ = std::min(opt_.max_context, swa_ + rows_);
    keep_ = std::min(swa_ - 1, opt_.max_context);
    const size_t per_layer = (size_t) (n_conv_ - 1) * hist_ch();
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.swa) {
            // Sliding-window layers (40 of 48) only need a fixed ring of swa_ + rows_ rows (saves ~2.7 GiB at 32K q8_0!)
            B.keys = seq_alloc((size_t) ring_ * code_row(kfmt_), "the attention cache");
            B.kscale = kfmt_ == ink::kF16 ? nullptr
                                          : (uint16_t*) seq_alloc((size_t) ring_ * scale_row(kfmt_), "the attention cache");
            B.vals = seq_alloc((size_t) ring_ * code_row(vfmt_), "the attention cache");
            B.vscale = vfmt_ == ink::kF16 ? nullptr
                                          : (uint16_t*) seq_alloc((size_t) ring_ * scale_row(vfmt_), "the attention cache");
        } else {
            B.keys = kv_alloc(code_row(kfmt_), 1);
            B.kscale = kfmt_ == ink::kF16 ? nullptr : (uint16_t*) kv_alloc(scale_row(kfmt_), 1);
            B.vals = kv_alloc(code_row(vfmt_), 1);
            B.vscale = vfmt_ == ink::kF16 ? nullptr : (uint16_t*) kv_alloc(scale_row(vfmt_), 1);
        }
        B.hist = state_ + (size_t) il * per_layer;
    }
    if (dspark_on_) {
        ds_h4_ring_ = std::min(opt_.max_context, std::max(rows_, read_rows_) + 16);
        ds_ring_ = std::min(opt_.max_context, ds_swa_win_ + rows_);
        ds_keep_ = std::min(ds_swa_win_, opt_.max_context);
        ds_h4_ = (uint16_t*) seq_alloc((size_t) ds_h4_ring_ * 4 * (size_t) n_embd_ * sizeof(uint16_t),
                                       "the drafter captures");
        const size_t ds_row = (size_t) ds_kv_ * (size_t) ds_dim_ * sizeof(uint16_t);
        for (DSparkLayer& D : ds_blocks_) {
            if (D.swa) {
                D.k_ctx = (uint16_t*) seq_alloc((size_t) ds_ring_ * ds_row, "the drafter cache");
                D.v_ctx = (uint16_t*) seq_alloc((size_t) ds_ring_ * ds_row, "the drafter cache");
            } else {
                D.k_ctx = (uint16_t*) kv_alloc(ds_row, 1);
                D.v_ctx = (uint16_t*) kv_alloc(ds_row, 1);
            }
        }
    }
    if (const char* d = std::getenv("STRATA_INK_DUMP"); d && !dump_f_) {
        const std::string s = d;
        const size_t a = s.find(','), b = a == std::string::npos ? a : s.find(',', a + 1);
        if (b == std::string::npos) throw std::runtime_error("STRATA_INK_DUMP is file,slot:slot:...,pos");
        dump_f_ = std::fopen(s.substr(0, a).c_str(), "wb");
        if (!dump_f_) throw std::runtime_error("STRATA_INK_DUMP: cannot write " + s.substr(0, a));
        for (size_t at = a + 1; at < b;) {
            const size_t end = std::min(s.find(':', at), b);
            dump_slots_.push_back(std::atoi(s.substr(at, end - at).c_str()));
            at = end + 1;
        }
        dump_pos_ = std::atoll(s.substr(b + 1).c_str());
    }
}

void Inkling2::assign_scratch() {
    const size_t n = (size_t) rows_, e = (size_t) n_embd_;
    const size_t qd = (size_t) n_head_ * head_dim_, kvd = (size_t) n_kv_ * head_dim_;
    ain_ = fbuf(3 * n * e);
    mixo_ = fbuf(n * 3 * e);
    msg_ = fbuf(n * 4 * e);
    cat_ = fbuf(n * 2 * e);
    cg_ = fbuf(3 * n * rank_);
    cgain_ = fbuf(n * e);
    cforget_ = fbuf(n * e);
    q_ = fbuf(n * qd);
    k_ = fbuf(n * kvd);
    v_ = fbuf(n * kvd);
    rr_ = fbuf(n * n_head_ * n_rel_);
    gt_ = fbuf(n * qd);
    sk_ = fbuf(n * n_head_);
    dk_ = fbuf(n * n_kv_ * n_conv_);
    dv_ = fbuf(n * n_kv_ * n_conv_);
    att_ = fbuf(n * qd);
    xmix_ = fbuf(n * e);
    const size_t one_tok = std::max(ink::attend_floats(n_head_, n_kv_, head_dim_, opt_.max_context),
                                    (size_t) n_head_ * (size_t) opt_.max_context);
    score_floats_ = std::max(one_tok, std::min(kScoreFloats, one_tok * (size_t) std::min(rows_, 8)));
    score_ = fbuf(score_floats_);
    if (dspark_on_) {
        const size_t bs = (size_t) ds_block_size_;
        const size_t dqd = (size_t) ds_head_ * (size_t) ds_dim_;
        const size_t dkvd = (size_t) ds_kv_ * (size_t) ds_dim_;
        const size_t m_ctx = std::max(n, bs);
        ds_ctx_ = fbuf(m_ctx * e);
        ds_ctxn_ = fbuf(m_ctx * e);
        ds_x_ = fbuf(bs * e);
        ds_xn_ = fbuf(bs * e);
        ds_qraw_ = fbuf(bs * dqd);
        ds_q_ = fbuf(bs * dqd);
        ds_kraw_ = fbuf(m_ctx * dkvd);
        ds_k_ = fbuf(m_ctx * dkvd);
        ds_v_ = fbuf(m_ctx * dkvd);
        ds_att_ = fbuf(bs * dqd);
        ds_ao_ = fbuf(bs * e);
        ds_ffg_ = fbuf(bs * (size_t) ds_ff_);
        ds_ffu_ = fbuf(bs * (size_t) ds_ff_);
        ds_ffh_ = fbuf(bs * (size_t) ds_ff_);
        ds_h_out_ = fbuf(bs * e);
        ds_part_floats_ = ink::dflash_attend_floats(ds_head_, ds_kv_, ds_block_size_, ds_dim_);
        ds_part_ = fbuf(ds_part_floats_);
        if (ds_has_markov_) {
            ds_markov_ctx_ = fbuf(e);
            ds_rnn_state_ = fbuf((size_t) ds_rank_);
            ds_z_ = fbuf((size_t) (2 * ds_rank_ + 2 * n_embd_));
            ds_proj_ = fbuf((size_t) (3 * ds_rank_));
            ds_out_vec_ = fbuf((size_t) ds_rank_);
            ds_bias_delta_ = fbuf((size_t) n_real_);
        }
        if (!d_ds_out_) {
            d_ds_out_ = (Likeliest*) dmalloc(bs * sizeof(Likeliest), "dspark out");
            d_ds_at_ = (long long*) dmalloc(2 * sizeof(long long), "dspark pos");
            h_ds_at_ = (long long*) hmalloc(2 * sizeof(long long), "pinned memory");
            d_ds_prev_ = (int32_t*) dmalloc(sizeof(int32_t), "dspark prev");
            h_ds_prev_ = (int32_t*) hmalloc(sizeof(int32_t), "pinned memory");
        }
    }
}

size_t Inkling2::extra_bytes() const {
    size_t b = 0;
    void* buf[4];
    size_t bytes[4];
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || !B.swa) continue;
        for (int k = 0, m = sides(B, buf, bytes); k < m; ++k) b += (size_t) keep_ * bytes[k];
    }
    if (dspark_on_) {
        b += (size_t) 4 * (size_t) n_embd_ * sizeof(uint16_t);
        const size_t ds_row = (size_t) ds_kv_ * (size_t) ds_dim_ * sizeof(uint16_t);
        for (const DSparkLayer& D : ds_blocks_)
            if (D.swa) b += 2 * (size_t) ds_keep_ * ds_row;
    }
    return b;
}

void Inkling2::save_layer(int il, int64_t pos, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.hist) {
        ck(cudaMemcpy(dst + (size_t) (B.hist - state_) * sizeof(float), B.hist,
                      (size_t) (n_conv_ - 1) * hist_ch() * sizeof(float), cudaMemcpyDeviceToHost),
           "save state");
    }
    if (!B.swa || !B.keys) return;
    uint8_t* out = dst + state_n_ * sizeof(float);
    void* buf[4];
    size_t bytes[4];
    for (int j = 0; j < il; ++j) {
        if (!runs(j) || !blocks_[(size_t) j].swa) continue;
        for (int k = 0, m = sides(blocks_[(size_t) j], buf, bytes); k < m; ++k) out += (size_t) keep_ * bytes[k];
    }
    for (int k = 0, m = sides(B, buf, bytes); k < m; ++k) {
        const size_t row = bytes[k];
        std::memset(out, 0, (size_t) keep_ * row);
        window_runs(pos, ring_, keep_, [&](size_t slot, size_t at, size_t cnt) {
            ck(cudaMemcpy(out + slot * row, (const uint8_t*) buf[k] + at * row, cnt * row, cudaMemcpyDeviceToHost),
               "save state");
        });
        out += (size_t) keep_ * row;
    }
}

void Inkling2::save_last(int64_t pos, uint8_t* dst) {
    Engine::save_last(pos, dst);
    if (!dspark_on_ || !ds_h4_) return;
    uint8_t* out = dst + state_n_ * sizeof(float);
    void* buf[4];
    size_t bytes[4];
    for (int j = 0; j < (int) blocks_.size(); ++j) {
        if (!runs(j) || !blocks_[(size_t) j].swa) continue;
        for (int k = 0, m = sides(blocks_[(size_t) j], buf, bytes); k < m; ++k) out += (size_t) keep_ * bytes[k];
    }
    const size_t h4_row = (size_t) 4 * (size_t) n_embd_ * sizeof(uint16_t);
    if (pos > 0) {
        const size_t at = (size_t) ((pos - 1) % ds_h4_ring_);
        ck(cudaMemcpy(out, (const uint8_t*) ds_h4_ + at * h4_row, h4_row, cudaMemcpyDeviceToHost), "save state");
    } else {
        std::memset(out, 0, h4_row);
    }
    out += h4_row;
    const size_t ds_row = (size_t) ds_kv_ * (size_t) ds_dim_ * sizeof(uint16_t);
    for (const DSparkLayer& D : ds_blocks_) {
        if (!D.swa) continue;
        for (const uint16_t* p : {D.k_ctx, D.v_ctx}) {
            std::memset(out, 0, (size_t) ds_keep_ * ds_row);
            window_runs(pos, ds_ring_, ds_keep_, [&](size_t slot, size_t at, size_t cnt) {
                ck(cudaMemcpy(out + slot * ds_row, (const uint8_t*) p + at * ds_row, cnt * ds_row,
                              cudaMemcpyDeviceToHost),
                   "save state");
            });
            out += (size_t) ds_keep_ * ds_row;
        }
    }
}

void Inkling2::load_extra(const uint8_t* src, int64_t pos) {
    void* buf[4];
    size_t bytes[4];
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || !B.swa) continue;
        for (int k = 0, m = sides(B, buf, bytes); k < m; ++k) {
            const size_t row = bytes[k];
            window_runs(pos, ring_, keep_, [&](size_t slot, size_t at, size_t cnt) {
                ck(cudaMemcpy((uint8_t*) buf[k] + at * row, src + slot * row, cnt * row, cudaMemcpyHostToDevice),
                   "load state");
            });
            src += (size_t) keep_ * row;
        }
    }
    if (dspark_on_ && ds_h4_) {
        const size_t h4_row = (size_t) 4 * (size_t) n_embd_ * sizeof(uint16_t);
        if (pos > 0) {
            const size_t at = (size_t) ((pos - 1) % ds_h4_ring_);
            ck(cudaMemcpy((uint8_t*) ds_h4_ + at * h4_row, src, h4_row, cudaMemcpyHostToDevice), "load state");
        }
        src += h4_row;
        const size_t ds_row = (size_t) ds_kv_ * (size_t) ds_dim_ * sizeof(uint16_t);
        for (const DSparkLayer& D : ds_blocks_) {
            if (!D.swa) continue;
            for (uint16_t* p : {D.k_ctx, D.v_ctx}) {
                window_runs(pos, ds_ring_, ds_keep_, [&](size_t slot, size_t at, size_t cnt) {
                    ck(cudaMemcpy((uint8_t*) p + at * ds_row, src + slot * ds_row, cnt * ds_row,
                                  cudaMemcpyHostToDevice),
                       "load state");
                });
                src += (size_t) ds_keep_ * ds_row;
            }
        }
    }
}

size_t Inkling2::card_row_bytes() const {
    size_t all = 0;
    void* buf[4];
    size_t bytes[4];
    for (const Block& B : blocks_) {
        if (B.swa) continue;
        for (int k = 0, m = sides(B, buf, bytes); k < m; ++k) all += bytes[k];
    }
    void* dbuf[kDsSidesMax];
    size_t dbytes[kDsSidesMax];
    for (int k = 0, m = ds_sides(dbuf, dbytes); k < m; ++k) all += dbytes[k];
    return all;
}

void Inkling2::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    void* buf[4];
    size_t bytes[4];
    for (const Block& B : blocks_) {
        if (B.swa || !B.keys || n == 0) continue;
        for (int k = 0, m = sides(B, buf, bytes); k < m; ++k) {
            const size_t row = bytes[k];
            ck(cudaMemcpy(dst, (const uint8_t*) buf[k] + (size_t) first * row, (size_t) n * row, cudaMemcpyDeviceToHost),
               "save rows");
            dst += (size_t) n * row;
        }
    }
    void* dbuf[kDsSidesMax];
    size_t dbytes[kDsSidesMax];
    for (int k = 0, m = n ? ds_sides(dbuf, dbytes) : 0; k < m; ++k) {
        const size_t row = dbytes[k];
        ck(cudaMemcpy(dst, (const uint8_t*) dbuf[k] + (size_t) first * row, (size_t) n * row, cudaMemcpyDeviceToHost),
           "save rows");
        dst += (size_t) n * row;
    }
}

void Inkling2::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    void* buf[4];
    size_t bytes[4];
    for (const Block& B : blocks_) {
        if (B.swa || !B.keys || n == 0) continue;
        for (int k = 0, m = sides(B, buf, bytes); k < m; ++k) {
            const size_t row = bytes[k];
            ck(cudaMemcpy((uint8_t*) buf[k] + (size_t) first * row, src + (size_t) (first - from) * row,
                          (size_t) n * row, cudaMemcpyHostToDevice),
               "load rows");
            src += (size_t) count * row;
        }
    }
    void* dbuf[kDsSidesMax];
    size_t dbytes[kDsSidesMax];
    for (int k = 0, m = n ? ds_sides(dbuf, dbytes) : 0; k < m; ++k) {
        const size_t row = dbytes[k];
        ck(cudaMemcpy((uint8_t*) dbuf[k] + (size_t) first * row, src + (size_t) (first - from) * row,
                      (size_t) n * row, cudaMemcpyHostToDevice),
           "load rows");
        src += (size_t) count * row;
    }
}

// The blocks layer ip's depth mix reads: those pushed by the layers before it (and by itself when `with`), then the
// residual.  Rows from `first`.
ink::MixStates Inkling2::states(int ip, bool with, int first) const {
    ink::MixStates s;
    const size_t at = (size_t) first * row();
    for (int k = 0; k * block_size_ < (with ? ip + 1 : ip) && k * block_size_ < n_phys_; ++k) {
        s.p[s.n] = stream(1 + k) + at;
        s.stride[s.n++] = row();
    }
    s.p[s.n] = stream(kCur) + at;
    s.stride[s.n++] = row();
    return s;
}

// The loop's controller c on src (n rows of n_embd, stride src_stride): rms_norm(src - tanh(forget) src +
// tanh(gain) msg, norm_w, rms_eps_) -> dst (contiguous).  gain and forget from rms_norm(src) | rms_norm(msg) through
// rank_.  Fuses both input norms (norm_cat_pair) and the apply + output norm (control_apply_norm).
void Inkling2::control(const float* src, int src_stride, const float* msg, const Block& B, int c, const float* norm_w,
                       float* dst, int n) {
    const int e = n_embd_;
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
    const size_t cat_elems = (size_t) n * (size_t) (2 * e);
    if (n >= bf16_min_n() && B.ctrl_down[c].type == kTypeBF16 && bf16_x_ && cat_elems <= bf16_x_max_) {
        ink::norm_cat_pair_bf16(src, src_stride, msg, 4 * e, bf16_x_, e, n, kMixEps, st_);
        gemm_bf16(blas_, (const uint16_t*) B.ctrl_down[c].p, bf16_x_, cg_, 2 * e, B.ctrl_down[c].n_out,
                  B.ctrl_down[c].n_out, n);
    } else
#endif
    {
        ink::norm_cat_pair(src, src_stride, msg, 4 * e, cat_, e, n, kMixEps, st_);
        lin(B.ctrl_down[c], cat_, cg_, n);
    }
    lin_pair(B.ctrl_gain[c], B.ctrl_forget[c], cg_, cgain_, cforget_, n);
    ink::control_apply_norm(src, src_stride, msg, 4 * e, cgain_, cforget_, norm_w, dst, e, e, n, rms_eps_, st_);
}

void Inkling2::dump(const char* name, int il, const float* dev, int width, int stride, int n) {
    const int slot = ref_slot(il);
    if (!dump_f_ || std::find(dump_slots_.begin(), dump_slots_.end(), slot) == dump_slots_.end() || dump_pos_ < pos_ ||
        dump_pos_ >= pos_ + n)
        return;
    std::vector<float> h((size_t) width);
    ck(cudaStreamSynchronize(cs(st_)), "dump");
    ck(cudaMemcpy(h.data(), dev + (size_t) (dump_pos_ - pos_) * stride, (size_t) width * sizeof(float),
                  cudaMemcpyDeviceToHost),
       "dump");
    const std::string full = std::string(name) + "@" + std::to_string(slot);
    const uint32_t ln = (uint32_t) full.size();
    const uint64_t nn = (uint64_t) width;
    std::fwrite(&ln, 4, 1, dump_f_);
    std::fwrite(full.data(), 1, ln, dump_f_);
    std::fwrite(&nn, 8, 1, dump_f_);
    std::fwrite(h.data(), 4, (size_t) width, dump_f_);
    std::fflush(dump_f_);
}

// A picture's rows go into the model in calls of their own, a picture in one call or several: Inkling reads a picture
// causally (llama.cpp's mtmd_decode_use_non_causal does not list it), so it may be split where a prompt batch ends.
int64_t Inkling2::whole(int64_t at, int64_t m) const {
    for (const Image& im : images_) {
        if (at >= im.at + im.n) continue;
        return at < im.at ? std::min(m, im.at - at) : std::min(m, im.at + im.n - at);
    }
    return m;
}

// Whether the call at pos_ of n rows is a picture's: all of its rows one picture's, or none any picture's. A call that
// mixes them is refused (whole() makes none), since the first layer norms a call's rows all or none.
bool Inkling2::picture_call(int n) const {
    if (images_.empty()) return false;
    const Image* im = image_at(pos_);
    for (const Image& o : images_)
        if (o.at < pos_ + n && o.at + o.n > pos_ && (&o != im || pos_ + n > o.at + o.n))
            throw std::logic_error("a call mixes a picture's rows with other rows");
    return im != nullptr;
}

// A layer from its input to its router's copy.
void Inkling2::layer_head(Layer& L, int il, int n) {
    route_dump_slot_ = dump_f_ && n == 1 && pos_ == dump_pos_ &&
                               std::find(dump_slots_.begin(), dump_slots_.end(), ref_slot(il)) != dump_slots_.end()
                           ? ref_slot(il)
                           : -1;
    Block& B = blocks_[(size_t) il];
    const bool prof = prof_.on;
    double tp = prof ? prof_sync(st_) : 0;
    const int e = n_embd_, S = row(), H = n_head_, KV = n_kv_, D = head_dim_;
    const int qd = H * D, kvd = KV * D, CH = hist_ch();
    float* cur = stream(kCur);
    if (il == 0) {   // the embedding, normed, is the first block too
        // a picture's rows go in as the encoder made them (llama.cpp norms token embeddings only); whole() gives them
        // calls of their own, so what holds for the call's first row holds for all of them
        const bool picture = picture_call(n);
        if (!picture) ink::norm_rows(cur, S, fp(tok_norm_), cur, S, e, n, rms_eps_, st_);
        ink::copy_rows(cur, S, stream(1), S, e, n, st_);
    }
    const bool msgs = B.pass >= 1;
    if (msgs && B.ip == core_start_) {
        // a later pass starts from the prelude's output, with the last pass's last block and output as its bank
        ink::copy_rows(stream(1 + (core_start_ + block_size_) / block_size_), S, stream(kBank), S, e, n, st_);
        ink::copy_rows(cur, S, stream(kBankOut), S, e, n, st_);
        ink::copy_rows(stream(1 + core_start_ / block_size_), S, cur, S, e, n, st_);
    }
    dump("inp", il, cur, e, S, n);
    if (msgs) {
        ink::MixStates bank;
        bank.p[0] = stream(kBank);
        bank.p[1] = stream(kBankOut);
        bank.stride[0] = bank.stride[1] = S;
        bank.n = 2;
        ink::mix(bank, B.msg_query, 4, msg_, e, n, st_);
    }

    // the attention's inputs: Q's, and K's and V's where they differ from it
    const bool three = !B.swa || msgs;
    if (!three && B.attn_nq == 1 && !dump_f_) {
        // SWA layer without loop controllers: fuse mix + attn_norm into one launch
        ink::mix_norm(states(B.ip, false), fp(B.attn_res_query), fp(B.attn_norm), ain_, nullptr, e, n, rms_eps_, st_);
    } else {
        if (B.attn_nq) ink::mix(states(B.ip, false), fp(B.attn_res_query), B.attn_nq, mixo_, e, n, st_);
        const bool fused_ctrl_bf16 = msgs && n < kStageRows &&
                                     B.ctrl_down[0].type == kTypeBF16 && B.ctrl_down[1].type == kTypeBF16 &&
                                     B.ctrl_down[2].type == kTypeBF16 && B.ctrl_gain[0].type == kTypeBF16 &&
                                     B.ctrl_gain[1].type == kTypeBF16 && B.ctrl_gain[2].type == kTypeBF16 &&
                                     B.ctrl_forget[0].type == kTypeBF16 && B.ctrl_forget[1].type == kTypeBF16 &&
                                     B.ctrl_forget[2].type == kTypeBF16;
        const bool fused_ctrl_f32 = msgs && n < kStageRows &&
                                    B.ctrl_down[0].type == kTypeF32 && B.ctrl_down[1].type == kTypeF32 &&
                                    B.ctrl_down[2].type == kTypeF32 && B.ctrl_gain[0].type == kTypeF32 &&
                                    B.ctrl_gain[1].type == kTypeF32 && B.ctrl_gain[2].type == kTypeF32 &&
                                    B.ctrl_forget[0].type == kTypeF32 && B.ctrl_forget[1].type == kTypeF32 &&
                                    B.ctrl_forget[2].type == kTypeF32;
        if (fused_ctrl_bf16 || fused_ctrl_f32) {
            if (fused_ctrl_f32) {
                ink::CtrlDownSetF32 cd{};
                ink::CtrlGateSetF32 cg{};
                cd.count = cg.count = 3;
                for (int j = 0; j < 3; ++j) {
                    float* dst = ain_ + (size_t) j * n * e;
                    const float* src = B.attn_nq ? mixo_ + (size_t) (B.swa ? 0 : j) * e : cur;
                    const int src_stride = B.attn_nq ? B.attn_nq * e : S;
                    cd.cur[j] = src, cd.cur_stride[j] = src_stride;
                    cd.msg[j] = msg_ + (size_t) j * e, cd.msg_stride[j] = 4 * e;
                    cd.w[j] = fp(B.ctrl_down[j]);
                    cd.ch[j] = cg_ + (size_t) j * n * rank_;
                    cg.cur[j] = dst, cg.cur_stride[j] = e;
                    cg.src[j] = src, cg.src_stride[j] = src_stride;
                    cg.msg[j] = msg_ + (size_t) j * e, cg.msg_stride[j] = 4 * e;
                    cg.ch[j] = cd.ch[j];
                    cg.gw[j] = fp(B.ctrl_gain[j]);
                    cg.fw[j] = fp(B.ctrl_forget[j]);
                }
                ink::ctrl_down_f32(cd, e, rank_, n, st_);
                ink::ctrl_gate_f32(cg, e, rank_, n, st_);
            } else {
                ink::CtrlDownSet cd{};
                ink::CtrlGateSet cg{};
                cd.count = cg.count = 3;
                for (int j = 0; j < 3; ++j) {
                    float* dst = ain_ + (size_t) j * n * e;
                    const float* src = B.attn_nq ? mixo_ + (size_t) (B.swa ? 0 : j) * e : cur;
                    const int src_stride = B.attn_nq ? B.attn_nq * e : S;
                    cd.cur[j] = src, cd.cur_stride[j] = src_stride;
                    cd.msg[j] = msg_ + (size_t) j * e, cd.msg_stride[j] = 4 * e;
                    cd.w[j] = (const uint16_t*) B.ctrl_down[j].p;
                    cd.ch[j] = cg_ + (size_t) j * n * rank_;
                    cg.cur[j] = dst, cg.cur_stride[j] = e;
                    cg.src[j] = src, cg.src_stride[j] = src_stride;
                    cg.msg[j] = msg_ + (size_t) j * e, cg.msg_stride[j] = 4 * e;
                    cg.ch[j] = cd.ch[j];
                    cg.gw[j] = (const uint16_t*) B.ctrl_gain[j].p;
                    cg.fw[j] = (const uint16_t*) B.ctrl_forget[j].p;
                }
                ink::ctrl_down_bf16(cd, e, rank_, n, st_);
                ink::ctrl_gate_bf16(cg, e, rank_, n, st_);
            }
            const float* w0 = fp(B.swa ? B.attn_norm : B.q_inp_norm);
            const float* w1 = fp(B.swa ? B.attn_norm : B.k_inp_norm);
            const float* w2 = fp(B.swa ? B.attn_norm : B.v_inp_norm);
            ink::norm_rows_3(ain_, ain_ + (size_t) n * e, ain_ + (size_t) 2 * n * e, w0, w1, w2, e, n, rms_eps_, st_);
        } else {
            for (int j = 0; j < (three ? 3 : 1); ++j) {
                float* dst = ain_ + (size_t) j * n * e;
                const float* src = B.attn_nq ? mixo_ + (size_t) (B.swa ? 0 : j) * e : cur;
                const int src_stride = B.attn_nq ? B.attn_nq * e : S;
                const Dev& w = B.swa ? B.attn_norm : j == 0 ? B.q_inp_norm : j == 1 ? B.k_inp_norm : B.v_inp_norm;
                if (msgs) {
                    control(src, src_stride, msg_ + (size_t) j * e, B, j, fp(w), dst, n);
                } else {
                    ink::norm_rows(src, src_stride, fp(w), dst, e, e, n, rms_eps_, st_);
                }
            }
        }
    }
    const float* in0 = ain_;
    const float* in1 = three ? ain_ + (size_t) n * e : ain_;
    const float* in2 = three ? ain_ + (size_t) 2 * n * e : ain_;
    if (prof) { const double t1 = prof_sync(st_); prof_.ctrl += t1 - tp; tp = t1; }
    dump("attn_in_q", il, in0, e, e, n);

    bool proj_done = false;
    if (n <= 8 && bf16_warp_ && B.wq.type == kTypeBF16 && B.wk.type == kTypeBF16 && B.wv.type == kTypeBF16 &&
        B.wrel.type == kTypeBF16 && B.wgate.type == kTypeBF16 && B.wsink.type == kTypeBF16 &&
        (B.swa || (B.wkcp.type == kTypeBF16 && B.wvcp.type == kTypeBF16))) {
        Bf16Multi m{};
        auto add_p = [&](const Dev& w, const float* x, float* y) {
            const int k = m.count++;
            m.w[k] = (const uint16_t*) w.p;
            m.x[k] = x;
            m.y[k] = y;
            m.n_out[k] = w.n_out;
        };
        add_p(B.wq, in0, q_);
        add_p(B.wk, in1, k_);
        add_p(B.wv, in2, v_);
        add_p(B.wrel, in0, rr_);
        add_p(B.wgate, in0, gt_);
        add_p(B.wsink, in0, sk_);
        if (!B.swa) {
            add_p(B.wkcp, in1, dk_);
            add_p(B.wvcp, in2, dv_);
        }
        proj_done = gemv_bf16_multi(m, e, n, st_);
    }
    if (!proj_done && n == 1 && (!three || rows_ >= 2) &&
        B.wq.type != kTypeF32 && B.wq.type != kTypeBF16 && B.wk.type != kTypeF32 && B.wk.type != kTypeBF16 &&
        B.wv.type != kTypeF32 && B.wv.type != kTypeBF16 && B.wrel.type != kTypeF32 && B.wrel.type != kTypeBF16 &&
        B.wgate.type != kTypeF32 && B.wgate.type != kTypeBF16) {
        const size_t qstep = kernels::native_q8_1_bytes(e);
        void* qx0 = q8_;
        void* qx1 = three ? (uint8_t*) q8_ + qstep : q8_;
        void* qx2 = three ? (uint8_t*) q8_ + 2 * qstep : q8_;
        kernels::NativeMmvqMany m{};
        int types[8] = {};
        auto is_q = [](const Dev& w) { return w.type != kTypeF32 && w.type != kTypeBF16; };
        auto add_q = [&](const Dev& w, const void* qx, float* y) {
            const int k = m.count++;
            types[k] = (int) w.type;
            m.w[k] = w.p;
            m.x_q8_1[k] = qx;
            m.y[k] = y;
            m.n_out[k] = w.n_out;
        };
        add_q(B.wq, qx0, q_);
        add_q(B.wk, qx1, k_);
        add_q(B.wv, qx2, v_);
        add_q(B.wrel, qx0, rr_);
        add_q(B.wgate, qx0, gt_);
        const bool q_sink = is_q(B.wsink);
        if (q_sink) add_q(B.wsink, qx0, sk_);
        const bool q_kcp = !B.swa && is_q(B.wkcp);
        const bool q_vcp = !B.swa && is_q(B.wvcp);
        if (q_kcp) add_q(B.wkcp, qx1, dk_);
        if (q_vcp) add_q(B.wvcp, qx2, dv_);
        bool same_t = true;
        for (int k = 1; k < m.count; ++k) same_t = same_t && (types[k] == types[0]);
        const bool can_many = same_t && kernels::native_mmvq_many_fits(types[0], m, e);
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
        const bool can_mixed = !can_many && kernels::native_mmvq_mixed_fits(types, m, e);
#else
        const bool can_mixed = false;
#endif
        if (can_many || can_mixed) {
            if (three) {
                const float* xs[3] = {in0, in1, in2};
                void* qs[3] = {qx0, qx1, qx2};
                kernels::native_quantize_q8_1_many(xs, qs, 3, e, st_);
            } else {
                kernels::native_quantize_q8_1(in0, qx0, e, 1, st_);
            }
            if (can_many) {
                kernels::native_mmvq_many(types[0], m, e, st_);
                proj_done = true;
            }
#if !defined(__HIPCC__) && !defined(STRATA_GPU_METAL)
            else {
                proj_done = kernels::native_mmvq_mixed(types, m, e, st_);
            }
#endif
            if (proj_done) {
                if (!q_sink) lin(B.wsink, in0, sk_, 1);
                if (!B.swa && !q_kcp) lin(B.wkcp, in1, dk_, 1);
                if (!B.swa && !q_vcp) lin(B.wvcp, in2, dv_, 1);
            }
        }
    }
    if (!proj_done) {
        if (!three) {
            const Dev* ws[6] = {&B.wq, &B.wgate, &B.wk, &B.wv, &B.wrel, &B.wsink};
            float* ys[6] = {q_, gt_, k_, v_, rr_, sk_};
            lin_group(ws, ys, 6, in0, n);
        } else {
            const Dev* ws0[4] = {&B.wq, &B.wgate, &B.wrel, &B.wsink};
            float* ys0[4] = {q_, gt_, rr_, sk_};
            lin_group(ws0, ys0, 4, in0, n);
            if (!B.swa) {
                lin_pair(B.wk, B.wkcp, in1, k_, dk_, n);
                lin_pair(B.wv, B.wvcp, in2, v_, dv_, n);
            } else {
                lin(B.wk, in1, k_, n);
                lin(B.wv, in2, v_, n);
            }
        }
    }
    if (prof) { const double t1 = prof_sync(st_); prof_.proj += t1 - tp; tp = t1; }
    const auto snap_of = [&](const float* hist) -> float* {
        return snap_bits_ ? snap_at_ + (hist - state_) : nullptr;
    };
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    const int ring = B.swa ? ring_ : 0;
    if (!dump_f_ && D <= 128 && n_rel_ <= 128) {
        ink::QkvPost qp{q_, k_, v_, rr_, fp(B.k_conv), fp(B.v_conv), B.swa ? nullptr : dk_, B.swa ? nullptr : dv_,
                        B.hist, B.hist + kvd, CH, n_conv_, fp(B.q_clip), fp(B.rel_clip), qk_clip_, rel_clip_,
                        rms_eps_, !B.swa, log_floor_, log_alpha_, B.keys, B.vals, B.kscale, B.vscale, kfmt_, vfmt_,
                        ring, pos_, at, H, KV, D, n_rel_, n, snap_of(B.hist), snap_of(B.hist + kvd), rec_n_,
                        snap_bits_};
        ink::qkv_post(qp, st_);
    } else {
        ink::conv(k_, kvd, fp(B.k_conv), B.swa ? nullptr : dk_, KV, B.hist, CH, n_conv_, n, st_,
                  snap_of(B.hist), rec_n_, snap_bits_);
        ink::conv(v_, kvd, fp(B.v_conv), B.swa ? nullptr : dv_, KV, B.hist + kvd, CH, n_conv_, n, st_,
                  snap_of(B.hist + kvd), rec_n_, snap_bits_);
        dump("Kconv", il, k_, kvd, kvd, n);
        ink::clip(q_, D, H, n, fp(B.q_clip), qk_clip_, st_);
        ink::clip(k_, D, KV, n, nullptr, qk_clip_, st_);
        ink::norm_rows(v_, D, nullptr, v_, D, D, n * KV, rms_eps_, st_);
        ink::clip(rr_, n_rel_, H, n, fp(B.rel_clip), rel_clip_, st_);
        if (!B.swa) {
            ink::tau_scale(q_, qd, n, pos_, log_floor_, log_alpha_, st_, at);
            ink::tau_scale(rr_, H * n_rel_, n, pos_, log_floor_, log_alpha_, st_, at);
        }
        dump("Qcur", il, q_, qd, qd, n);
        dump("Kcur", il, k_, kvd, kvd, n);
        dump("Vcur", il, v_, kvd, kvd, n);
        dump("Rcur", il, rr_, H * n_rel_, H * n_rel_, n);
        store_side(k_, B.keys, B.kscale, kfmt_, at, n, ring);
        store_side(v_, B.vals, B.vscale, vfmt_, at, n, ring);
    }
    if (prof) { const double t1 = prof_sync(st_); prof_.conv += t1 - tp; tp = t1; }
    // a recorded launch is sized for the keys its recording is numbered by (head_key())
    const int sized = !at ? 0 : B.swa ? (int) std::min<int64_t>(int64_t(swa_) + n - 1, opt_.max_context) : room(n);
    const float* fused_gate = dump_f_ ? nullptr : gt_;
    ink::attend(q_, rr_, sk_, fp(B.rel_bias), B.ext, ink::KvSide{B.keys, B.kscale, kfmt_},
                ink::KvSide{B.vals, B.vscale, vfmt_}, pos_, n, B.swa ? swa_ : 0, att_, H, KV, D, n_rel_,
                1.f / std::sqrt((float) D), score_, score_floats_, st_, at, sized, ring, fused_gate);
    dump("attn", il, att_, qd, qd, n);
    if (!fused_gate) ink::sigmoid_gate(att_, gt_, (int64_t) n * qd, st_);
    if (prof) { const double t1 = prof_sync(st_); prof_.attn += t1 - tp; tp = t1; }
    lin(B.wo, att_, ao_, n);
    if (!dump_f_) {
        const bool start_block = (B.ip % block_size_ == 0);
        ink::conv_add_rows(ao_, e, fp(B.attn_post_conv), B.hist + 2 * kvd, CH, n_conv_, cur, S,
                           start_block ? stream(1 + B.ip / block_size_) : nullptr, S, start_block ? 1 : 0, n, st_,
                           snap_of(B.hist + 2 * kvd), rec_n_, snap_bits_);
    } else {
        ink::conv(ao_, e, fp(B.attn_post_conv), nullptr, 1, B.hist + 2 * kvd, CH, n_conv_, n, st_,
                  snap_of(B.hist + 2 * kvd), rec_n_, snap_bits_);
        dump("attn_out", il, ao_, e, e, n);
        // the first layer of a block starts a new residual stream, and its input joins the blocks
        if (B.ip % block_size_ == 0) {
            ink::copy_rows(cur, S, stream(1 + B.ip / block_size_), S, e, n, st_);
            ink::copy_rows(ao_, e, cur, S, e, n, st_);
        } else {
            ink::add_rows(cur, S, ao_, e, n, st_);
        }
    }
    if (prof) { const double t1 = prof_sync(st_); prof_.out += t1 - tp; tp = t1; }

    const bool need_xq = !batched(L, n);
    if (!msgs && !dump_f_ && (e % 32) == 0) {
        ink::mix_norm(states(B.ip, true), fp(B.ffn_res_query), fp(L.ffn_norm), xn_, need_xq ? xq_ : nullptr, e, n,
                      rms_eps_, st_);
    } else {
        ink::mix(states(B.ip, true), fp(B.ffn_res_query), 1, xmix_, e, n, st_);
        if (msgs) {
            if (n <= 8 && B.ctrl_down[3].type == kTypeF32 && B.ctrl_gain[3].type == kTypeF32 &&
                B.ctrl_forget[3].type == kTypeF32) {
                ink::CtrlDownSetF32 cd{};
                ink::CtrlGateSetF32 cg{};
                cd.count = cg.count = 1;
                cd.cur[0] = xmix_, cd.cur_stride[0] = e;
                cd.msg[0] = msg_ + (size_t) 3 * e, cd.msg_stride[0] = 4 * e;
                cd.w[0] = fp(B.ctrl_down[3]), cd.ch[0] = cg_;
                cg.cur[0] = xmix_, cg.cur_stride[0] = e;
                cg.msg[0] = msg_ + (size_t) 3 * e, cg.msg_stride[0] = 4 * e;
                cg.ch[0] = cg_;
                cg.gw[0] = fp(B.ctrl_gain[3]);
                cg.fw[0] = fp(B.ctrl_forget[3]);
                ink::ctrl_down_f32(cd, e, rank_, n, st_);
                ink::ctrl_gate_f32(cg, e, rank_, n, st_);
                ink::norm_rows(xmix_, e, fp(L.ffn_norm), xn_, e, e, n, rms_eps_, st_);
            } else if (n <= 8 && B.ctrl_down[3].type == kTypeBF16 && B.ctrl_gain[3].type == kTypeBF16 &&
                       B.ctrl_forget[3].type == kTypeBF16) {
                ink::CtrlDownSet cd{};
                ink::CtrlGateSet cg{};
                cd.count = cg.count = 1;
                cd.cur[0] = xmix_, cd.cur_stride[0] = e;
                cd.msg[0] = msg_ + (size_t) 3 * e, cd.msg_stride[0] = 4 * e;
                cd.w[0] = (const uint16_t*) B.ctrl_down[3].p, cd.ch[0] = cg_;
                cg.cur[0] = xmix_, cg.cur_stride[0] = e;
                cg.msg[0] = msg_ + (size_t) 3 * e, cg.msg_stride[0] = 4 * e;
                cg.ch[0] = cg_;
                cg.gw[0] = (const uint16_t*) B.ctrl_gain[3].p;
                cg.fw[0] = (const uint16_t*) B.ctrl_forget[3].p;
                ink::ctrl_down_bf16(cd, e, rank_, n, st_);
                ink::ctrl_gate_bf16(cg, e, rank_, n, st_);
                ink::norm_rows(xmix_, e, fp(L.ffn_norm), xn_, e, e, n, rms_eps_, st_);
            } else {
                control(xmix_, e, msg_ + (size_t) 3 * e, B, 3, fp(L.ffn_norm), xn_, n);
            }
        } else {
            ink::norm_rows(xmix_, e, fp(L.ffn_norm), xn_, e, e, n, rms_eps_, st_);
        }
        if (need_xq) kernels::native_quantize_q8_1(xn_, xq_, e * n, 1, st_);   // the rows back to back, as lin() quantizes a batch
    }
    dump("ffn_in", il, xn_, e, e, n);
    if (prof) { const double t1 = prof_sync(st_); prof_.ffn_in += t1 - tp; tp = t1; }
    if (!batched(L, n)) moe_router(L, n);
}

// The recordings of a full layer's head are numbered by the keys they are sized for; a window layer's never reads
// more than its window.
int Inkling2::head_key(int il, int n) const { return blocks_[(size_t) il].swa ? 0 : room_key(n); }

void Inkling2::layer_tail(Layer&, int il, int n) {
    const double tp = prof_.on ? prof_sync(st_) : 0;
    const Block& B = blocks_[(size_t) il];
    const int e = n_embd_, kvd = n_kv_ * head_dim_;
    dump("moe_out", il, fo_, e, e, n);
    float* h_ffn = B.hist + 2 * kvd + e;
    if (!dump_f_) {
        ink::conv_add_rows(fo_, e, fp(B.ffn_post_conv), h_ffn, hist_ch(), n_conv_, stream(kCur), row(), nullptr, 0, 0,
                           n, st_, snap_bits_ ? snap_at_ + (h_ffn - state_) : nullptr, rec_n_, snap_bits_);
    } else {
        ink::conv(fo_, e, fp(B.ffn_post_conv), nullptr, 1, h_ffn, hist_ch(), n_conv_, n, st_,
                  snap_bits_ ? snap_at_ + (h_ffn - state_) : nullptr, rec_n_, snap_bits_);
        dump("ffn_out", il, fo_, e, e, n);
        ink::add_rows(stream(kCur), row(), fo_, e, n, st_);
    }
    dump("l_out", il, stream(kCur), e, row(), n);
    if (dspark_on_) {
        const int slot = ds_slot_of(il);
        if (slot >= 0) {
            const long long* at = recording_ ? at_ : nullptr;
            if (il == n_layer_ - 1) {
                ink::mix(states(n_phys_, false, 0), fp(out_res_query_), 1, xmix_, e, n, st_);
                ink::dflash_store_h4(xmix_, e, ds_h4_, pos_, slot, e, n, st_, ds_h4_ring_, at);
            } else {
                ink::dflash_store_h4(stream(kCur), row(), ds_h4_, pos_, slot, e, n, st_, ds_h4_ring_, at);
            }
        }
    }
    if (prof_.on) prof_.tail += prof_sync(st_) - tp;
}

void Inkling2::draft_rows(const int32_t*, int first, int n) {
    if (!dspark_on_ || first >= n) return;
    const double tp = prof_.on ? prof_sync(st_) : 0;
    const int m = n - first;
    const int64_t p0 = pos_ + first;
    const int kvd = ds_kv_ * ds_dim_;
    for (int l = 0; l < ds_layers_; ++l) {
        DSparkLayer& D = ds_blocks_[(size_t) l];
        ink::dflash_mix_h4(ds_h4_, fp(D.ctx_mix), ds_ctx_, n_embd_, m, st_, p0, ds_h4_ring_);
        rms_norm(ds_ctx_, fp(D.ctx_norm), ds_ctxn_, n_embd_, m, ds_eps_, st_);
        lin_pair(D.wk_ctx, D.wv_ctx, ds_ctxn_, ds_kraw_, ds_v_, m);
        head_norm_rope(ds_kraw_, ds_dim_, fp(D.k_ctx_norm), ds_k_, ds_dim_, ds_kv_, ds_rot_, ds_theta_scale_,
                       p0, m, ds_eps_, st_);
        if (D.swa) {
            const int r0 = (int) (p0 % ds_ring_), head = std::min(m, ds_ring_ - r0);
            store_f16(ds_k_, D.k_ctx, kvd, r0, head, st_);
            store_f16(ds_v_, D.v_ctx, kvd, r0, head, st_);
            if (head < m) {
                store_f16(ds_k_ + (size_t) head * kvd, D.k_ctx, kvd, 0, m - head, st_);
                store_f16(ds_v_ + (size_t) head * kvd, D.v_ctx, kvd, 0, m - head, st_);
            }
        } else {
            store_f16(ds_k_, D.k_ctx, kvd, p0, m, st_);
            store_f16(ds_v_, D.v_ctx, kvd, p0, m, st_);
        }
    }
    ahead_pos_ = -1;
    if (prof_.on) prof_.draft += prof_sync(st_) - tp;
}

void Inkling2::draft_block(int32_t token, int max_n, Likeliest* out, int& n_out) {
    n_out = 0;
    if (!dspark_on_ || pos_ < 1 || max_n < 1) return;
    const int n_pred = std::min(max_n, ds_block_size_ - 1);
    const int n_block = n_pred + 1;
    const int e = n_embd_;

    bool use_markov = ds_has_markov_;
    if (const char* v = std::getenv("STRATA_DSPARK_NO_MARKOV"); v && std::atoi(v) != 0) use_markov = false;

    // Upload anchor embedding, live position (for graph replay), and clamped anchor token to device.
    embed(token, h_r_);
    h_ds_at_[0] = pos_;
    h_ds_at_[1] = pos_;
    *h_ds_prev_ = std::clamp(token, 0, n_real_ - 1);
    copy2(h_r_, ds_x_, e, h_ds_at_, d_ds_at_, 2 * (int) (sizeof(long long) / 4), st_);
    copy2(h_ds_prev_, d_ds_prev_, 1, nullptr, nullptr, 0, st_);

    const auto body = [&](const long long* at_dev) {
        rms_norm(ds_x_, fp(ds_tok_norm_), ds_x_, e, 1, ds_eps_, st_);
        ck(cudaMemcpyAsync(ds_x_ + e, fp(ds_mask_embd_), (size_t) n_pred * (size_t) e * sizeof(float),
                           cudaMemcpyDeviceToDevice, cs(st_)),
           "dspark mask");

        const float scale = 1.f / std::sqrt((float) ds_dim_);
        for (int l = 0; l < ds_layers_; ++l) {
            const DSparkLayer& D = ds_blocks_[(size_t) l];
            rms_norm(ds_x_, fp(D.attn_norm), ds_xn_, e, n_block, ds_eps_, st_);
            bool qkv_done = false;
            if (bf16_warp_ && D.wq.type == kTypeBF16 && D.wk.type == kTypeBF16 && D.wv.type == kTypeBF16) {
                Bf16Multi m{};
                m.count = 3;
                m.w[0] = (const uint16_t*) D.wq.p, m.x[0] = ds_xn_, m.y[0] = ds_qraw_, m.n_out[0] = D.wq.n_out;
                m.w[1] = (const uint16_t*) D.wk.p, m.x[1] = ds_xn_, m.y[1] = ds_kraw_, m.n_out[1] = D.wk.n_out;
                m.w[2] = (const uint16_t*) D.wv.p, m.x[2] = ds_xn_, m.y[2] = ds_v_, m.n_out[2] = D.wv.n_out;
                qkv_done = gemv_bf16_multi(m, e, n_block, st_);
            }
            if (!qkv_done) {
                const Dev* ws[3] = {&D.wq, &D.wk, &D.wv};
                float* ys[3] = {ds_qraw_, ds_kraw_, ds_v_};
                lin_group(ws, ys, 3, ds_xn_, n_block);
            }
            head_norm_rope(ds_qraw_, ds_dim_, fp(D.q_norm), ds_q_, ds_dim_, ds_head_, ds_rot_, ds_theta_scale_,
                           pos_, n_block, ds_eps_, st_, nullptr, nullptr, 1, at_dev);
            head_norm_rope(ds_kraw_, ds_dim_, fp(D.k_norm), ds_k_, ds_dim_, ds_kv_, ds_rot_, ds_theta_scale_,
                           pos_, n_block, ds_eps_, st_, nullptr, nullptr, 1, at_dev);
            ink::dflash_attend(ds_q_, D.k_ctx, D.v_ctx, ds_k_, ds_v_, ds_att_, pos_, n_block,
                               D.swa ? ds_swa_win_ : 0, ds_head_, ds_kv_, ds_dim_, scale, st_,
                               D.swa ? ds_ring_ : 0, at_dev, ds_part_, ds_part_floats_);
            lin(D.wo, ds_att_, ds_ao_, n_block);
            ink::add_rows(ds_x_, e, ds_ao_, e, n_block, st_);

            const bool fuse_ds = (e % 32) == 0 && D.ffn_gate.type != kTypeF32 && D.ffn_gate.type != kTypeBF16 &&
                                 D.ffn_up.type != kTypeF32 && D.ffn_up.type != kTypeBF16;
            if (fuse_ds) {
                kernels::native_add_rms_norm_q8_1(ds_x_, nullptr, fp(D.ffn_norm), ds_xn_, xq_, e, n_block, ds_eps_,
                                                  sum_threads(e), st_);
                lin_pair(D.ffn_gate, D.ffn_up, ds_xn_, ds_ffg_, ds_ffu_, n_block, xq_);
            } else {
                rms_norm(ds_x_, fp(D.ffn_norm), ds_xn_, e, n_block, ds_eps_, st_);
                bool ff_done = false;
                if (bf16_warp_ && D.ffn_gate.type == kTypeBF16 && D.ffn_up.type == kTypeBF16) {
                    Bf16Multi m{};
                    m.count = 2;
                    m.w[0] = (const uint16_t*) D.ffn_gate.p, m.x[0] = ds_xn_, m.y[0] = ds_ffg_, m.n_out[0] = D.ffn_gate.n_out;
                    m.w[1] = (const uint16_t*) D.ffn_up.p, m.x[1] = ds_xn_, m.y[1] = ds_ffu_, m.n_out[1] = D.ffn_up.n_out;
                    ff_done = gemv_bf16_multi(m, e, n_block, st_);
                }
                if (!ff_done) lin_pair(D.ffn_gate, D.ffn_up, ds_xn_, ds_ffg_, ds_ffu_, n_block);
            }
            const int ds_q8_max = (mmq_ && !recording_) ? 8 : 32;
            if ((ds_ff_ % 32) == 0 && n_block <= ds_q8_max && D.ffn_down.type != kTypeF32 && D.ffn_down.type != kTypeBF16) {
                kernels::native_swiglu_quantize_q8_1(ds_ffg_, ds_ffu_, q8_, ds_ff_, n_block, st_);
                lin(D.ffn_down, ds_ffh_, ds_ao_, n_block, q8_);
            } else {
                swiglu_clamp(ds_ffg_, ds_ffu_, ds_ffh_, n_block * ds_ff_, INFINITY, st_);
                lin(D.ffn_down, ds_ffh_, ds_ao_, n_block);
            }
            ink::add_rows(ds_x_, e, ds_ao_, e, n_block, st_);
        }

        rms_norm(ds_x_ + (size_t) e, fp(ds_out_norm_), ds_h_out_, e, n_pred, ds_eps_, st_);
        lin(output_, ds_h_out_, wlogits_, n_pred);

        if (use_markov) {
            ink::dflash_mix_h4(ds_h4_, fp(ds_markov_ctx_mix_), ds_markov_ctx_, e, 1, st_, pos_ - 1, ds_h4_ring_,
                               at_dev, -1);
            if (ds_markov_ctx_norm_.p)
                rms_norm(ds_markov_ctx_, fp(ds_markov_ctx_norm_), ds_markov_ctx_, e, 1, ds_eps_, st_);
            ck(cudaMemsetAsync(ds_rnn_state_, 0, (size_t) ds_rank_ * sizeof(float), cs(st_)), "dspark rnn reset");
            for (int k = 0; k < n_pred; ++k) {
                const int32_t* prev_dev = k == 0 ? d_ds_prev_ : &d_ds_out_[k - 1].token;
                ink::dspark_pack_z(ds_rnn_state_, (const uint16_t*) ds_markov_w1_.p, 0,
                                   ds_h_out_ + (size_t) k * (size_t) e, ds_markov_ctx_, ds_z_, ds_rank_, e, st_,
                                   prev_dev, n_real_);
                lin(ds_joint_proj_, ds_z_, ds_proj_, 1);
                ink::dspark_rnn_step(ds_rnn_state_, ds_proj_, fp(ds_joint_bias_), ds_out_vec_, ds_rank_, st_);
                lin(ds_markov_w2_, ds_out_vec_, ds_bias_delta_, 1);
                float* row_logits = wlogits_ + (size_t) k * (size_t) n_vocab_;
                ink::dspark_bias_likeliest(row_logits, ds_bias_delta_, fp(ds_markov_w2_bias_), n_real_, softcap_,
                                           d_ds_out_ + k, st_);
            }
        } else {
            finish_logits(wlogits_, n_pred);
            for (int k = 0; k < n_pred; ++k)
                likeliest(wlogits_ + (size_t) k * (size_t) n_vocab_, n_real_, d_ds_out_ + k, st_);
        }
    };

    if (opt_.graphs && !opt_.dump) {
        const auto key = std::make_tuple(bound_, n_pred, use_markov);
        void*& g = ds_graphs_[key];
        if (!g) g = record_fn([&] { body(d_ds_at_); });
        ck(cudaGraphLaunch((cudaGraphExec_t) g, cs(st_)), "dspark graph");
    } else {
        body(nullptr);
    }
    ck(cudaMemcpyAsync(out, d_ds_out_, (size_t) n_pred * sizeof(Likeliest), cudaMemcpyDeviceToHost, cs(st_)),
       "dspark out");
    ck(cudaStreamSynchronize(cs(st_)), "dspark block");
    n_out = n_pred;
}

// The model's output: the depth mix of every block and the residual, normed.
void Inkling2::output_rows(int first, int rows, float* h) {
    ink::mix(states(n_phys_, false, first), fp(out_res_query_), 1, h, n_embd_, rows, st_);
    ink::norm_rows(h, n_embd_, fp(out_norm_), h, n_embd_, n_embd_, rows, rms_eps_, st_);
}

void Inkling2::finish_logits(float* logits, int rows) {
    ink::finish_logits(logits, n_vocab_, n_real_, rows, softcap_, st_);
}

// llama.cpp's MoE graph for this model: sigmoid gates, the n_used largest of gate + bias, and weights from the bare
// gates over their sum (+ 1e-20), times expert_weights_scale.  Each expert's down scale multiplies its output, so it
// goes on its weight here.  With CacheBias, cached experts get +bias in logit space before sigmoid for selection
// while weights stay the unbiased gates.
void Inkling2::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs,
                     const CacheBias* cb) const {
    const Block& B = blocks_[(size_t) il];
    const bool use_cb = cb && cb->bias > 0.f && cb->slots;
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        const float gate = use_cb && cb->slots[e]
                               ? 1.f / (1.f + std::exp(-(logits[e] + cb->bias))) : probs[e];
        pick[e] = B.probs_b.empty() ? gate : gate + B.probs_b[(size_t) e];
    }
    const bool dumping = route_dump_slot_ >= 0 && ref_slot(il) == route_dump_slot_;
    if (dumping) dump_host("moe_pick", route_dump_slot_, pick, n_expert_);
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
    for (int k = 0; k < n_used_; ++k) {
        w[k] = w[k] / (sum + 1e-20f) * w_scale_;
        if (!B.d_scale.empty()) w[k] *= B.d_scale[(size_t) ids[k]];
    }
    if (dumping) {
        float f[64];
        for (int k = 0; k < n_used_ && k < 64; ++k) f[k] = (float) ids[k];
        dump_host("moe_ids", route_dump_slot_, f, n_used_);
        dump_host("moe_w", route_dump_slot_, w, n_used_);
    }
}

// A call's routing on the card for moe_card(): route()'s sigmoid gates, the n_used largest of gate + bias (the lower
// expert first among equals), the weights over their sum, times each expert's down scale and expert_weights_scale.
// The same picks as route(); a weight may differ in its last bits (the kernel floors the sum at 6.1e-5 where route()
// adds 1e-20, and multiplies the down scale before expert_weights_scale).
bool Inkling2::route_card(int il, int n, int32_t* ids, float* w) {
    // A prompt batch routes on the host (moe_rows()): the card's picks are the same, but its weights differ in the
    // last bits, and on a long prompt that moved the answer more than two runs of one build differ.
    if (n >= kStageRows) return false;
    const Block& B = blocks_[(size_t) il];
    if ((!B.probs_b.empty() && !B.probs_b_dev) || (!B.d_scale.empty() && !B.d_scale_dev) || w_scale_ == 0.f) return false;
    route_rows(rl_, n_expert_, n_used_, n, 1, 1.f, B.probs_b_dev, B.d_scale_dev, true, w_scale_, ids, w, st_);
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    ck(cudaStreamIsCapturing(cs(st_), &capturing), "route check");
    if (route_check_ && capturing == cudaStreamCaptureStatusNone) {   // a recording is not run: nothing to compare
        std::vector<float> lg((size_t) n * n_expert_), wc((size_t) n * n_used_), tmp((size_t) 2 * n_expert_), wh((size_t) n_used_);
        std::vector<int32_t> ic((size_t) n * n_used_);
        std::vector<int> ih((size_t) n_used_);
        ck(cudaStreamSynchronize(cs(st_)), "route check");
        ck(cudaMemcpy(lg.data(), rl_, lg.size() * sizeof(float), cudaMemcpyDeviceToHost), "route check");
        ck(cudaMemcpy(ic.data(), ids, ic.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "route check");
        ck(cudaMemcpy(wc.data(), w, wc.size() * sizeof(float), cudaMemcpyDeviceToHost), "route check");
        for (int t = 0; t < n; ++t) {
            route(il, lg.data() + (size_t) t * n_expert_, -1, ih.data(), wh.data(), tmp.data());
            ++checked_rows_;
            bool picks = true, weights = true;
            for (int k = 0; k < n_used_; ++k) {
                const size_t at = (size_t) t * n_used_ + (size_t) k;
                if (ic[at] != ih[(size_t) k]) picks = false;
                const float d = std::fabs(wc[at] - wh[(size_t) k]) / std::max(std::fabs(wh[(size_t) k]), 1e-30f);
                worst_weight_ = std::max(worst_weight_, d);
                if (d > 1e-5f) weights = false;
            }
            pick_misses_ += !picks;
            weight_misses_ += picks && !weights;
        }
    }
    return true;
}

Inkling2::~Inkling2() {
    // ds_graphs_ entries were registered in Engine::graphs_ by record_fn() and are destroyed in ~Engine().
    ds_graphs_.clear();
    if (route_check_)
        std::fprintf(stderr, "STRATA_INK_ROUTE_CHECK: %lld rows routed on the card, %lld with other picks than route(), "
                             "%lld with a weight off by more than 1e-5 (worst %.3g)\n",
                     checked_rows_, pick_misses_, weight_misses_, (double) worst_weight_);
}

void Inkling2::dump_host(const char* name, int slot, const float* x, int n) const {
    const std::string full = std::string(name) + "@" + std::to_string(slot);
    const uint32_t ln = (uint32_t) full.size();
    const uint64_t nn = (uint64_t) n;
    std::fwrite(&ln, 4, 1, dump_f_);
    std::fwrite(full.data(), 1, ln, dump_f_);
    std::fwrite(&nn, 8, 1, dump_f_);
    std::fwrite(x, 4, (size_t) n, dump_f_);
    std::fflush(dump_f_);
}

void Inkling2::moe_shared(const Layer&, int, int n) {
    ck(cudaMemsetAsync(fo_, 0, (size_t) n * n_embd_ * sizeof(float), cs(st_)), "experts");
}

}  // namespace strata::poly
