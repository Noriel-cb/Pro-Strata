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

}  // namespace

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
    load_shape();
    auto need = [](bool ok, const std::string& what) {
        if (!ok) throw std::runtime_error("unsupported model: " + what);
    };
    auto num = [&](const char* key) {
        const MetaValue* v = meta_in(*gg_, key);
        need(v && v->is_num(), std::string("no inkling2.") + key);
        return v->num();
    };
    auto list = [&](const char* key) -> const MetaValue& {
        const MetaValue* v = meta_in(*gg_, key);
        need(v && v->type == MetaType::ARRAY && (int) v->items.size() == n_layer_,
             std::string("inkling2.") + key + " is not a list of block_count values");
        return *v;
    };
    const MetaValue& heads = list("attention.head_count");
    const MetaValue& kv = list("attention.head_count_kv");
    const MetaValue& pattern = list("attention.sliding_window_pattern");
    n_head_ = (int) heads.items[0].u;
    n_kv_ = (int) kv.items[0].u;
    for (int i = 0; i < n_layer_; ++i)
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
    core_start_ = (int) num("loop.core_start");
    core_end_ = (int) num("loop.core_end");
    passes_ = (int) num("num_loops");
    rank_ = (int) num("loop.gate_rank");
    n_phys_ = n_layer_ - (passes_ - 1) * (core_end_ - core_start_);
    need(passes_ >= 1 && core_start_ >= 0 && core_start_ < core_end_ && core_end_ <= n_phys_ && rank_ > 0,
         "bad loop shape");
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
    // the pattern is by llama.cpp's slot: the file's layers first, then the later passes' (ref_slot())
    is_swa_.assign((size_t) n_phys_, 1);
    for (int i = 0; i < n_phys_; ++i) is_swa_[(size_t) i] = pattern.items[(size_t) i].u != 0;
    for (int i = n_phys_; i < n_layer_; ++i) {
        const int ip = core_start_ + (i - n_phys_) % (core_end_ - core_start_);
        need((pattern.items[(size_t) i].u != 0) == (is_swa_[(size_t) ip] != 0), "the window pattern differs between passes");
    }
    if (opt_.kv_format != KvFmt::kFp16) throw std::runtime_error("inkling2: only --kv f16 is kept");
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
    // no window of guesses (the convolutions keep no snapshots); a token alone is recorded (Layer::fixed)
    opt_.window = 1;
}

void Inkling2::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    B.ip = phys(il);
    B.pass = pass_of(il);
    B.swa = is_swa_[(size_t) B.ip] != 0;
    // The attention's launches read the position on the card when they are recorded.  STRATA_INK_DUMP reads
    // values on the host in the middle of a layer, which a recording cannot.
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
        // the converter's order: layer j of the core asks with Q = q[2j], K = kv[2j], V = kv[2j + 1], FFN = q[2j + 1]
        if (dense_) {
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

int Inkling2::widest() const { return std::max(n_head_ * head_dim_, 2 * n_embd_); }

void Inkling2::alloc_caches() {
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    const size_t per_layer = (size_t) (n_conv_ - 1) * hist_ch();
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        B.keys = (uint16_t*) kv_alloc(row, 1);
        B.vals = (uint16_t*) kv_alloc(row, 1);
        B.hist = state_ + (size_t) il * per_layer;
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
    cg_ = fbuf(n * rank_);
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
    score_ = fbuf(kScoreFloats);
}

void Inkling2::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (!B.hist) return;
    ck(cudaMemcpy(dst + (size_t) (B.hist - state_) * sizeof(float), B.hist,
                  (size_t) (n_conv_ - 1) * hist_ch() * sizeof(float), cudaMemcpyDeviceToHost),
       "save state");
}

size_t Inkling2::card_row_bytes() const {
    size_t layers = 0;
    for (const Block& B : blocks_) layers += B.keys != nullptr;
    return layers * 2 * (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
}

void Inkling2::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    for (const Block& B : blocks_) {
        if (!B.keys || n == 0) continue;
        for (const uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy(dst, (const uint8_t*) cache + (size_t) first * row, (size_t) n * row, cudaMemcpyDeviceToHost),
               "save rows");
            dst += (size_t) n * row;
        }
    }
}

void Inkling2::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    cover(first + n);
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t row = (size_t) n_kv_ * head_dim_ * sizeof(uint16_t);
    for (const Block& B : blocks_) {
        if (!B.keys || n == 0) continue;
        for (uint16_t* cache : {B.keys, B.vals}) {
            ck(cudaMemcpy((uint8_t*) cache + (size_t) first * row, src + (size_t) (first - from) * row, (size_t) n * row,
                          cudaMemcpyHostToDevice),
               "load rows");
            src += (size_t) count * row;
        }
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

// The loop's controller c on x (n rows of n_embd, contiguous): x - tanh(forget) x + tanh(gain) msg, gain and forget
// from rms_norm(x) | rms_norm(msg) through a rank of rank_.
void Inkling2::control(float* x, const float* msg, const Block& B, int c, int n) {
    const int e = n_embd_;
    ink::norm_rows(x, e, nullptr, cat_, 2 * e, e, n, kMixEps, st_);
    ink::norm_rows(msg, 4 * e, nullptr, cat_ + e, 2 * e, e, n, kMixEps, st_);
    lin(B.ctrl_down[c], cat_, cg_, n);
    lin(B.ctrl_gain[c], cg_, cgain_, n);
    lin(B.ctrl_forget[c], cg_, cforget_, n);
    ink::control_apply(x, e, msg, 4 * e, cgain_, cforget_, e, n, st_);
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
    if (B.attn_nq) ink::mix(states(B.ip, false), fp(B.attn_res_query), B.attn_nq, mixo_, e, n, st_);
    const bool three = !B.swa || msgs;
    for (int j = 0; j < (three ? 3 : 1); ++j) {
        float* dst = ain_ + (size_t) j * n * e;
        const float* src = B.attn_nq ? mixo_ + (size_t) (B.swa ? 0 : j) * e : cur;
        int src_stride = B.attn_nq ? B.attn_nq * e : S;
        if (msgs) {
            ink::copy_rows(src, src_stride, dst, e, e, n, st_);
            control(dst, msg_ + (size_t) j * e, B, j, n);
            src = dst;
            src_stride = e;
        }
        const Dev& w = B.swa ? B.attn_norm : j == 0 ? B.q_inp_norm : j == 1 ? B.k_inp_norm : B.v_inp_norm;
        ink::norm_rows(src, src_stride, fp(w), dst, e, e, n, rms_eps_, st_);
    }
    const float* in0 = ain_;
    const float* in1 = three ? ain_ + (size_t) n * e : ain_;
    const float* in2 = three ? ain_ + (size_t) 2 * n * e : ain_;
    dump("attn_in_q", il, in0, e, e, n);

    lin(B.wq, in0, q_, n);
    lin(B.wk, in1, k_, n);
    lin(B.wv, in2, v_, n);
    lin(B.wrel, in0, rr_, n);
    lin(B.wgate, in0, gt_, n);
    lin(B.wsink, in0, sk_, n);
    if (!B.swa) {
        lin(B.wkcp, in1, dk_, n);
        lin(B.wvcp, in2, dv_, n);
    }
    ink::conv(k_, kvd, fp(B.k_conv), B.swa ? nullptr : dk_, KV, B.hist, CH, n_conv_, n, st_);
    ink::conv(v_, kvd, fp(B.v_conv), B.swa ? nullptr : dv_, KV, B.hist + kvd, CH, n_conv_, n, st_);
    dump("Kconv", il, k_, kvd, kvd, n);
    ink::clip(q_, D, H, n, fp(B.q_clip), qk_clip_, st_);
    ink::clip(k_, D, KV, n, nullptr, qk_clip_, st_);
    ink::norm_rows(v_, D, nullptr, v_, D, D, n * KV, rms_eps_, st_);
    ink::clip(rr_, n_rel_, H, n, fp(B.rel_clip), rel_clip_, st_);
    const long long* at = recording_ ? at_ : nullptr;   // a recorded launch: the tokens from what at_ holds
    if (!B.swa) {
        ink::tau_scale(q_, qd, n, pos_, log_floor_, log_alpha_, st_, at);
        ink::tau_scale(rr_, H * n_rel_, n, pos_, log_floor_, log_alpha_, st_, at);
    }
    dump("Qcur", il, q_, qd, qd, n);
    dump("Kcur", il, k_, kvd, kvd, n);
    dump("Vcur", il, v_, kvd, kvd, n);
    dump("Rcur", il, rr_, H * n_rel_, H * n_rel_, n);
    if (at) {
        store_f16_at(k_, B.keys, kvd, at, n, 0, st_);
        store_f16_at(v_, B.vals, kvd, at, n, 0, st_);
    } else {
        store_f16(k_, B.keys, kvd, pos_, n, st_);
        store_f16(v_, B.vals, kvd, pos_, n, st_);
    }
    // a recorded launch is sized for the keys its recording is numbered by (head_key())
    const int sized = !at ? 0 : B.swa ? (int) std::min<int64_t>(int64_t(swa_) + n - 1, opt_.max_context) : room(n);
    ink::attend(q_, rr_, sk_, fp(B.rel_bias), B.ext, B.keys, B.vals, pos_, n, B.swa ? swa_ : 0, att_, H, KV, D, n_rel_,
                1.f / std::sqrt((float) D), score_, kScoreFloats, st_, at, sized);
    dump("attn", il, att_, qd, qd, n);
    ink::sigmoid_gate(att_, gt_, (int64_t) n * qd, st_);
    lin(B.wo, att_, ao_, n);
    ink::conv(ao_, e, fp(B.attn_post_conv), nullptr, 1, B.hist + 2 * kvd, CH, n_conv_, n, st_);
    dump("attn_out", il, ao_, e, e, n);

    // the first layer of a block starts a new residual stream, and its input joins the blocks
    if (B.ip % block_size_ == 0) {
        ink::copy_rows(cur, S, stream(1 + B.ip / block_size_), S, e, n, st_);
        ink::copy_rows(ao_, e, cur, S, e, n, st_);
    } else {
        ink::add_rows(cur, S, ao_, e, n, st_);
    }

    ink::mix(states(B.ip, true), fp(B.ffn_res_query), 1, xmix_, e, n, st_);
    if (msgs) control(xmix_, msg_ + (size_t) 3 * e, B, 3, n);
    ink::norm_rows(xmix_, e, fp(L.ffn_norm), xn_, e, e, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, e * n, 1, st_);   // the rows back to back, as lin() quantizes a batch
    dump("ffn_in", il, xn_, e, e, n);
    if (!batched(L, n)) moe_router(L, n);
}

// The recordings of a full layer's head are numbered by the keys they are sized for; a window layer's never reads
// more than its window.
int Inkling2::head_key(int il, int n) const { return blocks_[(size_t) il].swa ? 0 : room_key(n); }

void Inkling2::layer_tail(Layer&, int il, int n) {
    const Block& B = blocks_[(size_t) il];
    const int e = n_embd_, kvd = n_kv_ * head_dim_;
    dump("moe_out", il, fo_, e, e, n);
    ink::conv(fo_, e, fp(B.ffn_post_conv), nullptr, 1, B.hist + 2 * kvd + e, hist_ch(), n_conv_, n, st_);
    dump("ffn_out", il, fo_, e, e, n);
    ink::add_rows(stream(kCur), row(), fo_, e, n, st_);
    dump("l_out", il, stream(kCur), e, row(), n);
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
// goes on its weight here.
void Inkling2::route(int il, const float* logits, int32_t, int* ids, float* w, float* probs) const {
    const Block& B = blocks_[(size_t) il];
    float* pick = probs + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        probs[e] = 1.f / (1.f + std::exp(-logits[e]));
        pick[e] = B.probs_b.empty() ? probs[e] : probs[e] + B.probs_b[(size_t) e];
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
