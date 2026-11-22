// inkling_ref: a plain CPU reference of Inkling 2 Mini's forward pass (llama.cpp's inkling2 with the loop of
// inkling2_loop), float32, one sequence, for proving strata-poly's port stage by stage (22 November 2026).
// It mirrors llama.cpp's src/models/inkling2.cpp and inkling2-loop.cpp (master, 21 November 2026) on the GGUF that
// Unsloth's build reads: arch `inkling2` with `num_loops` / `loop.core_start` / `loop.core_end`, the loop controllers
// as blk.N.loop_{attn,k,v,mlp}_{down,gain,forget} and the cross-pass message queries as loop_res_query (q) and
// loop_kv_res_query (kv), which llama.cpp's converter splits per core layer i as Q q[2i], K kv[2i], V kv[2i+1],
// FFN q[2i+1] (convert: Inkling2LoopModel.modify_tensors).  Weights are read with ggml's own dequantizers.
//
//   inkling_ref --model F.gguf --ids ids.txt [--force forced.txt] [--gen N] [--out out.json]
//               [--dump-slot S --dump-token T --dump dump.bin] [--threads N] [--kv-f16 0|1] [--swap-kv-msg]
//
// ids.txt / forced.txt: token ids separated by spaces or commas.  The prompt goes through as one batch; then N steps of
// one token each, fed the --force tokens when given (so each step's distribution compares with the referee's at the
// same place) and otherwise this program's own argmax.  out.json: per step the top 20 (id, log-probability), the
// argmax and the token fed next.  --swap-kv-msg swaps the K and V message queries (a check that a proof can see it).
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_threads = 8;

void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)> & f) {
    const int nt = (int) std::max<int64_t>(1, std::min<int64_t>(g_threads, n));
    if (nt == 1) { f(0, n); return; }
    std::vector<std::thread> th;
    const int64_t per = (n + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        const int64_t a = t * per, b = std::min(n, a + per);
        if (a < b) th.emplace_back([&f, a, b] { f(a, b); });
    }
    for (auto & x : th) x.join();
}

[[noreturn]] void die(const std::string & s) { throw std::runtime_error(s); }

// ---- the file ------------------------------------------------------------------------------------------------------

struct Model;

struct Tensor {
    std::string name;
    ggml_type type = GGML_TYPE_F32;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t off = 0;   // from the start of the file
    size_t row_bytes() const { return ggml_row_size(type, ne[0]); }
};

struct Model {
    FILE * f = nullptr;
    gguf_context * g = nullptr;
    ggml_context * meta = nullptr;
    std::map<std::string, Tensor> t;

    explicit Model(const char * path) {
        gguf_init_params p = {true, &meta};
        g = gguf_init_from_file(path, p);
        if (!g) die(std::string("cannot read ") + path);
        const size_t data = gguf_get_data_offset(g);
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            Tensor x;
            x.name = gguf_get_tensor_name(g, i);
            x.type = gguf_get_tensor_type(g, i);
            const ggml_tensor * m = ggml_get_tensor(meta, x.name.c_str());
            for (int d = 0; d < 4; ++d) x.ne[d] = m->ne[d];
            x.off = data + gguf_get_tensor_offset(g, i);
            t[x.name] = x;
        }
        f = std::fopen(path, "rb");
        if (!f) die(std::string("cannot open ") + path);
    }
    const Tensor * find(const std::string & n) const { auto it = t.find(n); return it == t.end() ? nullptr : &it->second; }
    const Tensor & get(const std::string & n) const { auto p = find(n); if (!p) die("no tensor " + n); return *p; }
    void read(uint64_t off, size_t n, void * dst) const {
#if defined(_WIN32)
        if (_fseeki64(f, (long long) off, SEEK_SET) != 0) die("seek");
#else
        if (fseeko(f, (off_t) off, SEEK_SET) != 0) die("seek");
#endif
        if (std::fread(dst, 1, n, f) != n) die("short read");
    }
    int64_t key(const char * k) const { const int64_t id = gguf_find_key(g, k); if (id < 0) die(std::string("no key ") + k); return id; }
    uint32_t u32(const char * k) const {
        const int64_t id = key(k);
        switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
            case GGUF_TYPE_INT32: return (uint32_t) gguf_get_val_i32(g, id);
            default: die(std::string("not an integer: ") + k);
        }
    }
    float f32(const char * k) const { return gguf_get_val_f32(g, key(k)); }
    std::vector<bool> bools(const char * k) const {
        const int64_t id = key(k);
        const size_t n = gguf_get_arr_n(g, id);
        const uint8_t * d = (const uint8_t *) gguf_get_arr_data(g, id);
        std::vector<bool> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = d[i] != 0;
        return v;
    }
    std::vector<uint32_t> u32s(const char * k) const {
        const int64_t id = key(k);
        const size_t n = gguf_get_arr_n(g, id);
        std::vector<uint32_t> v(n);
        if (gguf_get_arr_type(g, id) == GGUF_TYPE_UINT32 || gguf_get_arr_type(g, id) == GGUF_TYPE_INT32) std::memcpy(v.data(), gguf_get_arr_data(g, id), n * 4);
        else die(std::string("not an integer array: ") + k);
        return v;
    }
};

// a whole tensor (or one 2-D slice of a 3-D one) as floats, [ne1][ne0]
std::vector<float> floats(const Model & m, const Tensor & x, int64_t slice = 0) {
    const int64_t rows = x.ne[1], n0 = x.ne[0];
    const size_t rb = x.row_bytes();
    std::vector<uint8_t> raw(rb * rows);
    m.read(x.off + (uint64_t) slice * rb * rows, raw.size(), raw.data());
    std::vector<float> out((size_t) rows * n0);
    if (x.type == GGML_TYPE_F32) { std::memcpy(out.data(), raw.data(), out.size() * 4); return out; }
    const ggml_type_traits * tr = ggml_get_type_traits(x.type);
    if (!tr || !tr->to_float) die("no dequantizer for " + x.name);
    parallel_for(rows, [&](int64_t a, int64_t b) {
        for (int64_t r = a; r < b; ++r) tr->to_float(raw.data() + r * rb, out.data() + r * n0, n0);
    });
    return out;
}

bool g_ggml_experts = false;

// --ggml-experts: Y[t][o] = W[o] . X[t] for slice `slice` of x by ggml-cpu's dot product, X quantized to its type's
// vec_dot_type first (strata-poly's cpu_experts)
void ggml_matvec(const Model & m, const Tensor & x, int64_t slice, const float * X, int64_t T, float * Y) {
    const int64_t n_in = x.ne[0], n_out = x.ne[1];
    const size_t rb = x.row_bytes();
    std::vector<uint8_t> raw(rb * n_out);
    m.read(x.off + (uint64_t) slice * rb * n_out, raw.size(), raw.data());
    const ggml_type_traits_cpu * tr = ggml_get_type_traits_cpu(x.type);
    if (!tr || !tr->vec_dot) die("ggml-cpu has no dot product for " + x.name);
    const ggml_type vt = tr->vec_dot_type;
    const size_t qb = ggml_row_size(vt, n_in);
    std::vector<uint8_t> xq(qb * T);
    for (int64_t t = 0; t < T; ++t) ggml_get_type_traits_cpu(vt)->from_float(X + t * n_in, xq.data() + t * qb, n_in);
    parallel_for(n_out, [&](int64_t a, int64_t b) {
        for (int64_t o = a; o < b; ++o)
            for (int64_t t = 0; t < T; ++t) tr->vec_dot((int) n_in, Y + t * n_out + o, 0, raw.data() + o * rb, 0, xq.data() + t * qb, 0, 1);
    });
}

// Y[t][o] = sum_i W[o][i] X[t][i]; W is [n_out][n_in] floats
void matmul(const std::vector<float> & W, int64_t n_in, int64_t n_out, const float * X, float * Y, int64_t T) {
    parallel_for(n_out, [&](int64_t a, int64_t b) {
        for (int64_t o = a; o < b; ++o) {
            const float * w = W.data() + o * n_in;
            for (int64_t t = 0; t < T; ++t) {
                const float * x = X + t * n_in;
                double s = 0;
                for (int64_t i = 0; i < n_in; ++i) s += (double) w[i] * x[i];
                Y[t * n_out + o] = (float) s;
            }
        }
    });
}

using Vec = std::vector<float>;   // [T][n]

void rms_norm(float * x, int64_t n, float eps, const float * w = nullptr) {
    double s = 0;
    for (int64_t i = 0; i < n; ++i) s += (double) x[i] * x[i];
    const float r = (float) (1.0 / std::sqrt(s / n + eps));
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] * r * (w ? w[i] : 1.f);
}

// ---- the model's numbers -------------------------------------------------------------------------------------------

struct Shape {
    int n_embd, n_head, n_kv, head, n_layer_phys, n_slot, n_expert, n_used, n_ff, n_conv, n_rel, extent, swa,
        block, core_start, core_end, passes, rank;
    int64_t n_vocab_unpadded, n_vocab;
    float eps, qk_clip, rel_clip, log_floor, log_alpha, situ_beta, situ_lb, w_scale, softcap;
    std::vector<bool> is_swa;   // by physical layer
};

struct PhysLayer {
    bool swa = true;
    Vec wq, wk, wv, wo, wgate, wsink, wrel, wkcp, wvcp;   // [n_out][n_in]
    Vec q_clip, rel_clip, rel_bias, k_conv, v_conv, attn_post_conv, ffn_post_conv;
    Vec attn_norm, q_inp_norm, k_inp_norm, v_inp_norm, attn_res_query, ffn_res_query, ffn_norm;
    Vec gate_inp, probs_b;
    const Tensor * gate_up = nullptr, * down = nullptr;
    Vec gate_up_scale, down_scale;   // per expert, empty when the file has none
    // loop controllers (core layers): Q, K, V, FFN
    Vec ctrl_down[4], ctrl_gain[4], ctrl_forget[4];
    Vec msg_query;   // [4][n_embd]: Q, K, V, FFN
};

struct SlotState {   // a cache slot: its keys, values and convolution history
    Vec k, v;          // [pos][n_kv*head]
    Vec hist;          // [n_conv-1][channels]: K (n_kv*head), V, attention output (n_embd), FFN output (n_embd)
};

struct Dump {
    FILE * f = nullptr;
    std::vector<int> slots;
    int token = -1;
    void put(const char * name, int s, const float * x, int64_t n, int64_t token_in_batch) {
        if (!f || std::find(slots.begin(), slots.end(), s) == slots.end() || token_in_batch != token) return;
        const std::string full = std::string(name) + "@" + std::to_string(s);
        const uint32_t ln = (uint32_t) full.size();
        const uint64_t nn = (uint64_t) n;
        std::fwrite(&ln, 4, 1, f); std::fwrite(full.data(), 1, ln, f); std::fwrite(&nn, 8, 1, f); std::fwrite(x, 4, n, f);
    }
};

struct Ref {
    const Model & m;
    Shape S;
    std::vector<PhysLayer> L;
    Vec tok_norm, out_norm, out_res_query;
    std::vector<SlotState> st;
    int64_t n_past = 0;
    Dump dump;
    bool kv_f16 = true;
    bool swap_kv_msg = false;

    explicit Ref(const Model & mm) : m(mm) {}

    std::string blk(int i, const char * n) const { return "blk." + std::to_string(i) + "." + n; }
    Vec F(const std::string & n) const { return floats(m, m.get(n)); }
    Vec Fopt(const std::string & n) const { const Tensor * x = m.find(n); return x ? floats(m, *x) : Vec(); }

    void load() {
        const char * a = "inkling2.";
        auto k = [&](const char * s) { static std::string b; b = std::string(a) + s; return b.c_str(); };
        S.n_embd = (int) m.u32(k("embedding_length"));
        S.n_slot = (int) m.u32(k("block_count"));
        S.n_head = (int) m.u32s(k("attention.head_count"))[0];
        S.n_kv = (int) m.u32s(k("attention.head_count_kv"))[0];
        S.head = (int) m.u32(k("attention.key_length"));
        S.n_expert = (int) m.u32(k("expert_count"));
        S.n_used = (int) m.u32(k("expert_used_count"));
        S.n_ff = (int) m.u32(k("expert_feed_forward_length"));
        S.n_conv = (int) m.u32(k("shortconv.l_cache"));
        S.n_rel = (int) m.u32(k("attention.relative_length"));
        S.extent = (int) m.u32(k("attention.relative_extent"));
        S.swa = (int) m.u32(k("attention.sliding_window"));
        S.block = (int) m.u32(k("attn_res.block_size"));
        S.core_start = (int) m.u32(k("loop.core_start"));
        S.core_end = (int) m.u32(k("loop.core_end"));
        S.passes = (int) m.u32(k("num_loops"));
        S.rank = (int) m.u32(k("loop.gate_rank"));
        S.n_vocab = (int64_t) m.u32(k("vocab_size"));
        S.n_vocab_unpadded = (int64_t) m.u32(k("vocab_size_unpadded"));
        S.eps = m.f32(k("attention.layer_norm_rms_epsilon"));
        S.qk_clip = m.f32(k("attention.qk_clip"));
        S.rel_clip = m.f32(k("attention.relative_clip"));
        S.log_floor = (float) m.u32(k("attention.log_scale_floor"));
        S.log_alpha = m.f32(k("attention.log_scale_alpha"));
        S.situ_beta = m.f32(k("activation.situ_beta"));
        S.situ_lb = m.f32(k("activation.situ_linear_beta"));
        S.w_scale = m.f32(k("expert_weights_scale"));
        S.softcap = m.f32(k("final_logit_softcapping"));
        S.is_swa = m.bools(k("attention.sliding_window_pattern"));
        S.n_layer_phys = S.n_slot - (S.passes - 1) * (S.core_end - S.core_start);
        if (S.n_layer_phys <= 0 || (int) S.is_swa.size() < S.n_layer_phys) die("bad loop shape");
        std::fprintf(stderr, "inkling_ref: %d physical layers, %d slots, core [%d, %d) x %d, width %d, heads %d/%d x %d\n",
                     S.n_layer_phys, S.n_slot, S.core_start, S.core_end, S.passes, S.n_embd, S.n_head, S.n_kv, S.head);

        tok_norm = F("token_embd_norm.weight");
        out_norm = F("output_norm.weight");
        out_res_query = F("output_res_query.weight");
        const Vec qq = F("loop_res_query.weight"), kvq = F("loop_kv_res_query.weight");   // [24][n_embd]
        L.resize(S.n_layer_phys);
        for (int i = 0; i < S.n_layer_phys; ++i) {
            PhysLayer & P = L[i];
            P.swa = S.is_swa[i];
            P.wq = F(blk(i, "attn_q.weight")); P.wk = F(blk(i, "attn_k.weight")); P.wv = F(blk(i, "attn_v.weight"));
            P.wo = F(blk(i, "attn_output.weight")); P.wgate = F(blk(i, "attn_gate.weight"));
            P.wsink = F(blk(i, "attn_sink_proj.weight")); P.wrel = F(blk(i, "attn_rel.weight"));
            P.q_clip = F(blk(i, "attn_q_clip.weight")); P.rel_clip = F(blk(i, "attn_rel_clip.weight"));
            P.rel_bias = F(blk(i, "attn_rel_bias.weight"));
            P.k_conv = F(blk(i, "attn_k_conv.weight")); P.v_conv = F(blk(i, "attn_v_conv.weight"));
            P.attn_post_conv = F(blk(i, "attn_post_conv.weight")); P.ffn_post_conv = F(blk(i, "ffn_post_conv.weight"));
            if (P.swa) {
                P.attn_norm = F(blk(i, "attn_norm.weight"));
            } else {
                P.q_inp_norm = F(blk(i, "attn_q_inp_norm.weight")); P.k_inp_norm = F(blk(i, "attn_k_inp_norm.weight"));
                P.v_inp_norm = F(blk(i, "attn_v_inp_norm.weight"));
                P.wkcp = F(blk(i, "attn_k_conv_proj.weight")); P.wvcp = F(blk(i, "attn_v_conv_proj.weight"));
            }
            P.attn_res_query = Fopt(blk(i, "attn_res_query.weight"));
            P.ffn_res_query = F(blk(i, "ffn_res_query.weight"));
            P.ffn_norm = F(blk(i, "ffn_norm.weight"));
            P.gate_inp = F(blk(i, "ffn_gate_inp.weight"));
            P.probs_b = Fopt(blk(i, "exp_probs_b.bias"));
            P.gate_up = &m.get(blk(i, "ffn_gate_up_exps.weight"));
            P.down = &m.get(blk(i, "ffn_down_exps.weight"));
            P.gate_up_scale = Fopt(blk(i, "ffn_gate_up_exps.scale"));
            P.down_scale = Fopt(blk(i, "ffn_down_exps.scale"));
            if (i >= S.core_start && i < S.core_end) {
                const char * nm[4] = {"attn", "k", "v", "mlp"};
                for (int c = 0; c < 4; ++c) {
                    P.ctrl_down[c] = F(blk(i, (std::string("loop_") + nm[c] + "_down.weight").c_str()));
                    P.ctrl_gain[c] = F(blk(i, (std::string("loop_") + nm[c] + "_gain.weight").c_str()));
                    P.ctrl_forget[c] = F(blk(i, (std::string("loop_") + nm[c] + "_forget.weight").c_str()));
                }
                const int j = i - S.core_start;
                P.msg_query.resize(4 * (size_t) S.n_embd);
                const int src_kind[4] = {0, 1, 1, 0};                 // q, kv, kv, q
                int src_row[4] = {2 * j, 2 * j, 2 * j + 1, 2 * j + 1};
                if (swap_kv_msg) std::swap(src_row[1], src_row[2]);
                for (int c = 0; c < 4; ++c) {
                    const Vec & src = src_kind[c] == 0 ? qq : kvq;
                    std::memcpy(P.msg_query.data() + (size_t) c * S.n_embd, src.data() + (size_t) src_row[c] * S.n_embd, S.n_embd * 4);
                }
            }
            std::fprintf(stderr, "\rinkling_ref: layer %d loaded", i);
        }
        std::fprintf(stderr, "\n");
        st.resize(S.n_slot);
        const int ch = 2 * S.n_kv * S.head + 2 * S.n_embd;
        for (auto & s : st) s.hist.assign((size_t) (S.n_conv - 1) * ch, 0.f);
    }

    int phys(int slot) const {
        return slot < S.n_layer_phys ? slot : S.core_start + (slot - S.n_layer_phys) % (S.core_end - S.core_start);
    }

    // depth mix: states = rms_norm(blocks..., cur) [no weight, eps 1e-6]; for each query, softmax over the states of
    // (state . query) / sqrt(n_embd), and the weighted sum of the NORMALIZED states
    void mix(const std::vector<const Vec *> & blocks, const Vec & cur, const float * queries, int nq, Vec & out, int64_t T) {
        const int n = S.n_embd;
        const int ns = (int) blocks.size() + 1;
        out.assign((size_t) T * nq * n, 0.f);
        parallel_for(T, [&](int64_t a, int64_t b) {
            std::vector<float> s((size_t) ns * n);
            std::vector<double> sc(ns);
            for (int64_t t = a; t < b; ++t) {
                for (int k = 0; k < ns; ++k) {
                    const float * src = k < ns - 1 ? blocks[k]->data() + t * n : cur.data() + t * n;
                    std::memcpy(s.data() + (size_t) k * n, src, n * 4);
                    rms_norm(s.data() + (size_t) k * n, n, 1e-6f);
                }
                for (int q = 0; q < nq; ++q) {
                    double mx = -1e300;
                    for (int k = 0; k < ns; ++k) {
                        double d = 0;
                        for (int i = 0; i < n; ++i) d += (double) s[(size_t) k * n + i] * queries[(size_t) q * n + i];
                        sc[k] = d / std::sqrt((double) n);
                        mx = std::max(mx, sc[k]);
                    }
                    double z = 0;
                    for (int k = 0; k < ns; ++k) { sc[k] = std::exp(sc[k] - mx); z += sc[k]; }
                    float * o = out.data() + ((size_t) t * nq + q) * n;
                    for (int k = 0; k < ns; ++k) {
                        const float w = (float) (sc[k] / z);
                        for (int i = 0; i < n; ++i) o[i] += w * s[(size_t) k * n + i];
                    }
                }
            }
        });
    }

    // (1 - forget) cur + gain msg, from concat(rms_norm cur, rms_norm msg) through down, then tanh of gain and forget
    void control(Vec & cur, const Vec & msgs, int c, const PhysLayer & P, int64_t T, int nmsg) {
        const int n = S.n_embd, r = S.rank;
        Vec in((size_t) T * 2 * n), g((size_t) T * r), gain((size_t) T * n), forget((size_t) T * n);
        for (int64_t t = 0; t < T; ++t) {
            float * x = in.data() + t * 2 * n;
            std::memcpy(x, cur.data() + t * n, n * 4); rms_norm(x, n, 1e-6f);
            std::memcpy(x + n, msgs.data() + ((size_t) t * nmsg + c) * n, n * 4); rms_norm(x + n, n, 1e-6f);
        }
        matmul(P.ctrl_down[c], 2 * n, r, in.data(), g.data(), T);
        matmul(P.ctrl_gain[c], r, n, g.data(), gain.data(), T);
        matmul(P.ctrl_forget[c], r, n, g.data(), forget.data(), T);
        for (int64_t t = 0; t < T; ++t)
            for (int i = 0; i < n; ++i) {
                const size_t j = (size_t) t * n + i;
                const float gn = std::tanh(gain[j]), fg = std::tanh(forget[j]);
                cur[j] = cur[j] - fg * cur[j] + gn * msgs[((size_t) t * nmsg + c) * n + i];
            }
    }

    // causal short convolution with a residual over the slot's history at channel offset `off`; `dyn` [T][heads*n_conv]
    void convolve(Vec & x, int ch, const Vec & w, const Vec * dyn, int heads, SlotState & s, int off, int64_t T) {
        const int nc = S.n_conv, chs = 2 * S.n_kv * S.head + 2 * S.n_embd;
        // the inputs with the history ahead: [nc-1+T][ch]
        Vec in((size_t) (nc - 1 + T) * ch);
        for (int k = 0; k < nc - 1; ++k) std::memcpy(in.data() + (size_t) k * ch, s.hist.data() + (size_t) k * chs + off, ch * 4);
        std::memcpy(in.data() + (size_t) (nc - 1) * ch, x.data(), (size_t) T * ch * 4);
        for (int k = 0; k < nc - 1; ++k) std::memcpy(s.hist.data() + (size_t) k * chs + off, in.data() + (size_t) (T + k) * ch, ch * 4);
        const float sc = 1.f / std::sqrt((float) ((dyn ? 2 : 1) * nc + 1));
        const int per = dyn ? ch / heads : ch;
        parallel_for(T, [&](int64_t a, int64_t b) {
            for (int64_t t = a; t < b; ++t)
                for (int c = 0; c < ch; ++c) {
                    double o = 0;
                    for (int k = 0; k < nc; ++k) o += (double) in[(size_t) (t + k) * ch + c] * w[(size_t) c * nc + k];
                    if (dyn) {
                        const int h = c / per;
                        for (int lag = 0; lag < nc; ++lag)
                            o += (double) (*dyn)[(size_t) t * heads * nc + (size_t) h * nc + lag] * in[(size_t) (t + nc - 1 - lag) * ch + c];
                    }
                    x[(size_t) t * ch + c] = (float) ((x[(size_t) t * ch + c] + o) * sc);
                }
        });
    }

    // scale each row of `dim` down to an L2 norm of at most thr, after the optional per-channel scale [rows][dim]
    static void clip(float * x, int dim, int rows, const float * scale, float thr) {
        for (int r = 0; r < rows; ++r) {
            float * v = x + (size_t) r * dim;
            if (scale) for (int i = 0; i < dim; ++i) v[i] *= scale[(size_t) r * dim + i];
            double s = 0;
            for (int i = 0; i < dim; ++i) s += (double) v[i] * v[i];
            const double nrm = std::sqrt(s) + 1e-6;
            const float f = (float) std::clamp(thr / nrm, 0.0, 1.0);
            for (int i = 0; i < dim; ++i) v[i] *= f;
        }
    }

    static float f16r(float x) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)); }

    void layer(int slot, int ip, Vec & cur, std::vector<const Vec *> & blocks, std::vector<std::unique_ptr<Vec>> & owned,
               const Vec * msgs, int64_t T, const std::vector<int64_t> & pos) {
        const PhysLayer & P = L[ip];   // ip is the physical layer: a looped slot's weights are its core layer's
        if (phys(slot) != ip) die("slot " + std::to_string(slot) + " is not physical layer " + std::to_string(ip));
        SlotState & s = st[slot];
        const int n = S.n_embd, H = S.n_head, KV = S.n_kv, D = S.head, kvd = KV * D, qd = H * D;
        const bool swa = P.swa;
        auto put = [&](const char * nm, const Vec & v, int w) { for (int64_t t = 0; t < T; ++t) dump.put(nm, slot, v.data() + t * w, w, t); };
        put("inp", cur, n);
        const Vec inpSA = cur;

        Vec in3[3];
        if (!P.attn_res_query.empty()) {
            const int nq = swa ? 1 : 3;
            Vec mixed;
            mix(blocks, cur, P.attn_res_query.data(), nq, mixed, T);
            for (int j = 0; j < 3; ++j) {
                in3[j].resize((size_t) T * n);
                for (int64_t t = 0; t < T; ++t) std::memcpy(in3[j].data() + t * n, mixed.data() + ((size_t) t * nq + (swa ? 0 : j)) * n, n * 4);
            }
        } else {
            in3[0] = in3[1] = in3[2] = cur;
        }
        if (msgs) for (int j = 0; j < 3; ++j) control(in3[j], *msgs, j, P, T, 4);
        for (int j = 0; j < 3; ++j) {
            const float * w = swa ? P.attn_norm.data() : (j == 0 ? P.q_inp_norm : j == 1 ? P.k_inp_norm : P.v_inp_norm).data();
            for (int64_t t = 0; t < T; ++t) rms_norm(in3[j].data() + t * n, n, S.eps, w);
        }
        put("attn_in_q", in3[0], n);

        Vec q((size_t) T * qd), k((size_t) T * kvd), v((size_t) T * kvd), r((size_t) T * H * S.n_rel), gate((size_t) T * qd),
            sink((size_t) T * H);
        matmul(P.wq, n, qd, in3[0].data(), q.data(), T);
        matmul(P.wk, n, kvd, in3[1].data(), k.data(), T);
        matmul(P.wv, n, kvd, in3[2].data(), v.data(), T);
        matmul(P.wrel, n, H * S.n_rel, in3[0].data(), r.data(), T);
        matmul(P.wgate, n, qd, in3[0].data(), gate.data(), T);
        matmul(P.wsink, n, H, in3[0].data(), sink.data(), T);
        Vec dk, dv;
        if (!swa) {
            dk.resize((size_t) T * KV * S.n_conv); dv.resize((size_t) T * KV * S.n_conv);
            matmul(P.wkcp, n, KV * S.n_conv, in3[1].data(), dk.data(), T);
            matmul(P.wvcp, n, KV * S.n_conv, in3[2].data(), dv.data(), T);
        }
        convolve(k, kvd, P.k_conv, swa ? nullptr : &dk, KV, s, 0, T);
        convolve(v, kvd, P.v_conv, swa ? nullptr : &dv, KV, s, kvd, T);
        put("Kconv", k, kvd);
        for (int64_t t = 0; t < T; ++t) {
            clip(q.data() + t * qd, D, H, P.q_clip.data(), S.qk_clip);
            clip(k.data() + t * kvd, D, KV, nullptr, S.qk_clip);
            for (int h = 0; h < KV; ++h) rms_norm(v.data() + t * kvd + h * D, D, S.eps);
            clip(r.data() + t * H * S.n_rel, S.n_rel, H, P.rel_clip.data(), S.rel_clip);
            if (!swa) {
                const double tau = 1.0 + S.log_alpha * std::log(std::max(1.0, (double) (pos[t] + 1) / S.log_floor));
                for (int i = 0; i < qd; ++i) q[t * qd + i] = (float) (q[t * qd + i] * tau);
                for (int i = 0; i < H * S.n_rel; ++i) r[t * H * S.n_rel + i] = (float) (r[t * H * S.n_rel + i] * tau);
            }
        }
        put("Qcur", q, qd); put("Kcur", k, kvd); put("Vcur", v, kvd); put("Rcur", r, H * S.n_rel);

        // the cache: append this batch's keys and values
        const int64_t base = n_past;
        s.k.resize((size_t) (base + T) * kvd); s.v.resize((size_t) (base + T) * kvd);
        for (int64_t i = 0; i < T * kvd; ++i) {
            s.k[(size_t) base * kvd + i] = kv_f16 ? f16r(k[i]) : k[i];
            s.v[(size_t) base * kvd + i] = kv_f16 ? f16r(v[i]) : v[i];
        }
        const int ext = swa ? S.swa : S.extent;
        const int64_t nkv = base + T;
        Vec att((size_t) T * qd);
        const float kq_scale = 1.f / std::sqrt((float) D);
        parallel_for(T * H, [&](int64_t a, int64_t b) {
            std::vector<double> sc;
            std::vector<float> table(ext + 1);
            for (int64_t th = a; th < b; ++th) {
                const int64_t t = th / H; const int h = (int) (th % H); const int hk = h / (H / KV);
                const int64_t p = pos[t];
                // bias by distance: R(h) . rel_bias[:, e], e < ext; the padded zero row at ext; minus the sink logit
                const float * rr = r.data() + t * H * S.n_rel + (size_t) h * S.n_rel;
                for (int e = 0; e <= ext; ++e) {
                    double d = 0;
                    if (e < ext) for (int j = 0; j < S.n_rel; ++j) d += (double) rr[j] * P.rel_bias[(size_t) e * S.n_rel + j];
                    table[e] = (float) (d - sink[t * H + h]);
                }
                sc.assign(nkv, -INFINITY);
                double mx = 0;   // the zero sink takes part in the max
                for (int64_t j = 0; j < nkv; ++j) {
                    const int64_t dist = p - j;   // positions are 0..n-1 in order in this one sequence
                    if (dist < 0) continue;
                    if (swa && dist >= S.swa) continue;
                    const float * kk = s.k.data() + (size_t) j * kvd + (size_t) hk * D;
                    const float * qq = q.data() + t * qd + (size_t) h * D;
                    double d = 0;
                    for (int i = 0; i < D; ++i) d += (double) qq[i] * kk[i];
                    float bias = table[dist < ext ? (int) dist : ext];
                    bias = f16r(bias);   // llama.cpp adds the bias to the F16 mask flash attention takes
                    sc[j] = d * kq_scale + bias;
                    mx = std::max(mx, sc[j]);
                }
                double z = std::exp(0.0 - mx);
                for (int64_t j = 0; j < nkv; ++j) if (sc[j] != -INFINITY) { sc[j] = std::exp(sc[j] - mx); z += sc[j]; } else sc[j] = 0;
                float * o = att.data() + t * qd + (size_t) h * D;
                for (int i = 0; i < D; ++i) o[i] = 0;
                for (int64_t j = 0; j < nkv; ++j) {
                    if (sc[j] == 0) continue;
                    const float w = (float) (sc[j] / z);
                    const float * vv = s.v.data() + (size_t) j * kvd + (size_t) hk * D;
                    for (int i = 0; i < D; ++i) o[i] += w * vv[i];
                }
            }
        });
        put("attn", att, qd);
        for (int64_t i = 0; i < T * qd; ++i) att[i] *= 1.f / (1.f + std::exp(-gate[i]));
        Vec ao((size_t) T * n);
        matmul(P.wo, qd, n, att.data(), ao.data(), T);
        convolve(ao, n, P.attn_post_conv, nullptr, 1, s, 2 * kvd, T);
        put("attn_out", ao, n);

        if (ip % S.block == 0) {
            owned.push_back(std::make_unique<Vec>(inpSA));
            blocks.push_back(owned.back().get());
            cur = ao;
        } else {
            cur = inpSA;
            for (size_t i = 0; i < cur.size(); ++i) cur[i] += ao[i];
        }
        const Vec ffn_inp = cur;

        Vec x;
        mix(blocks, cur, P.ffn_res_query.data(), 1, x, T);
        if (msgs) control(x, *msgs, 3, P, T, 4);
        for (int64_t t = 0; t < T; ++t) rms_norm(x.data() + t * n, n, S.eps, P.ffn_norm.data());
        put("ffn_in", x, n);

        // router: F32, sigmoid, + selection bias, top n_used, weights = probs normalized (+1e-20), times w_scale
        Vec logits((size_t) T * S.n_expert);
        matmul(P.gate_inp, n, S.n_expert, x.data(), logits.data(), T);
        std::vector<int> sel((size_t) T * S.n_used);
        Vec wts((size_t) T * S.n_used);
        for (int64_t t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> sp(S.n_expert);
            std::vector<float> pr(S.n_expert);
            for (int e = 0; e < S.n_expert; ++e) {
                pr[e] = 1.f / (1.f + std::exp(-logits[t * S.n_expert + e]));
                sp[e] = {pr[e] + (P.probs_b.empty() ? 0.f : P.probs_b[e]), e};
            }
            std::partial_sort(sp.begin(), sp.begin() + S.n_used, sp.end(), [](auto & A, auto & B) { return A.first > B.first; });
            double sum = 0;
            for (int u = 0; u < S.n_used; ++u) { sel[t * S.n_used + u] = sp[u].second; sum += pr[sp[u].second]; }
            for (int u = 0; u < S.n_used; ++u) wts[t * S.n_used + u] = (float) (pr[sel[t * S.n_used + u]] / (sum + 1e-20) * S.w_scale);
        }
        if (dump.f && dump.token >= 0 && dump.token < T) {   // put() keeps the dump's slots
            Vec ids(S.n_used);
            for (int u = 0; u < S.n_used; ++u) ids[u] = (float) sel[dump.token * S.n_used + u];
            dump.put("moe_ids", slot, ids.data(), S.n_used, dump.token);
            dump.put("moe_w", slot, wts.data() + dump.token * S.n_used, S.n_used, dump.token);
        }
        Vec moe((size_t) T * n, 0.f);
        for (int e = 0; e < S.n_expert; ++e) {
            std::vector<int64_t> who; std::vector<float> ww;
            for (int64_t t = 0; t < T; ++t)
                for (int u = 0; u < S.n_used; ++u)
                    if (sel[t * S.n_used + u] == e) { who.push_back(t); ww.push_back(wts[t * S.n_used + u]); }
            if (who.empty()) continue;
            const Vec gu = g_ggml_experts ? Vec() : floats(m, *P.gate_up, e);    // [2*n_ff][n]
            const Vec dn = g_ggml_experts ? Vec() : floats(m, *P.down, e);       // [n][n_ff]
            const int64_t m_ = (int64_t) who.size();
            Vec xin((size_t) m_ * n), h((size_t) m_ * 2 * S.n_ff), act((size_t) m_ * S.n_ff), y((size_t) m_ * n);
            for (int64_t i = 0; i < m_; ++i) std::memcpy(xin.data() + i * n, x.data() + who[i] * n, n * 4);
            if (g_ggml_experts) ggml_matvec(m, *P.gate_up, e, xin.data(), m_, h.data());
            else matmul(gu, n, 2 * S.n_ff, xin.data(), h.data(), m_);
            const float gs = P.gate_up_scale.empty() ? 1.f : P.gate_up_scale[e];
            const float ds = P.down_scale.empty() ? 1.f : P.down_scale[e];
            for (int64_t i = 0; i < m_; ++i)
                for (int f = 0; f < S.n_ff; ++f) {
                    const float g = h[i * 2 * S.n_ff + f] * gs, u = h[i * 2 * S.n_ff + S.n_ff + f] * gs;
                    const float a1 = S.situ_beta * std::tanh(g / S.situ_beta) * (1.f / (1.f + std::exp(-g)));
                    const float u1 = S.situ_lb > 0 ? S.situ_lb * std::tanh(u / S.situ_lb) : u;
                    act[i * S.n_ff + f] = a1 * u1;
                }
            if (g_ggml_experts) ggml_matvec(m, *P.down, e, act.data(), m_, y.data());
            else matmul(dn, S.n_ff, n, act.data(), y.data(), m_);
            for (int64_t i = 0; i < m_; ++i)
                for (int c = 0; c < n; ++c) moe[who[i] * n + c] += ww[i] * y[i * n + c] * ds;
        }
        put("moe_out", moe, n);
        convolve(moe, n, P.ffn_post_conv, nullptr, 1, s, 2 * kvd + n, T);
        put("ffn_out", moe, n);
        cur = ffn_inp;
        for (size_t i = 0; i < cur.size(); ++i) cur[i] += moe[i];
        put("l_out", cur, n);
    }

    // T tokens at positions n_past.. through every slot in graph order; returns the logits of the last token
    Vec forward(const std::vector<int32_t> & ids) {
        const int64_t T = (int64_t) ids.size();
        const int n = S.n_embd;
        std::vector<int64_t> pos(T);
        for (int64_t t = 0; t < T; ++t) pos[t] = n_past + t;
        Vec cur((size_t) T * n);
        {
            const Tensor & E = m.get("token_embd.weight");
            const size_t rb = E.row_bytes();
            std::vector<uint8_t> raw(rb);
            const ggml_type_traits * tr = ggml_get_type_traits(E.type);
            for (int64_t t = 0; t < T; ++t) {
                m.read(E.off + (uint64_t) ids[t] * rb, rb, raw.data());
                if (E.type == GGML_TYPE_F32) std::memcpy(cur.data() + t * n, raw.data(), n * 4);
                else tr->to_float(raw.data(), cur.data() + t * n, n);
                rms_norm(cur.data() + t * n, n, S.eps, tok_norm.data());
            }
        }
        std::vector<std::unique_ptr<Vec>> owned;
        std::vector<const Vec *> blocks;
        const int cs = S.core_start, ce = S.core_end;
        for (int il = 0; il < cs; ++il) layer(il, il, cur, blocks, owned, nullptr, T, pos);
        const Vec prelude = cur;
        const std::vector<const Vec *> prelude_blocks = blocks;
        for (int pass = 0; pass < S.passes; ++pass) {
            std::vector<const Vec *> bank;
            Vec bank_out;
            if (pass > 0) {
                bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                bank_out = cur;
                cur = prelude;
                blocks = prelude_blocks;
            }
            for (int ip = cs; ip < ce; ++ip) {
                const int il = pass == 0 ? ip : S.n_layer_phys + (pass - 1) * (ce - cs) + (ip - cs);
                if (pass == 0) { layer(il, ip, cur, blocks, owned, nullptr, T, pos); continue; }
                Vec msgs;
                mix(bank, bank_out, L[ip].msg_query.data(), 4, msgs, T);
                layer(il, ip, cur, blocks, owned, &msgs, T, pos);
            }
            std::fprintf(stderr, "\rinkling_ref: pass %d done   ", pass);
        }
        for (int il = ce; il < S.n_layer_phys; ++il) layer(il, il, cur, blocks, owned, nullptr, T, pos);
        Vec x;
        mix(blocks, cur, out_res_query.data(), 1, x, T);
        Vec last(x.begin() + (T - 1) * n, x.begin() + T * n);
        rms_norm(last.data(), n, S.eps, out_norm.data());
        // lm head: one row at a time, F32 accumulation, softcap, the padded rows dropped
        const Tensor & O = m.get("output.weight");
        const size_t rb = O.row_bytes();
        Vec logits(S.n_vocab_unpadded);
        const int64_t chunk = 4096;
        std::vector<uint8_t> raw(rb * chunk);
        const ggml_type_traits * tr = ggml_get_type_traits(O.type);
        for (int64_t r0 = 0; r0 < S.n_vocab_unpadded; r0 += chunk) {
            const int64_t nr = std::min(chunk, S.n_vocab_unpadded - r0);
            m.read(O.off + (uint64_t) r0 * rb, rb * nr, raw.data());
            parallel_for(nr, [&](int64_t a, int64_t b) {
                std::vector<float> w(n);
                for (int64_t i = a; i < b; ++i) {
                    if (O.type == GGML_TYPE_F32) std::memcpy(w.data(), raw.data() + i * rb, n * 4);
                    else tr->to_float(raw.data() + i * rb, w.data(), n);
                    double s = 0;
                    for (int c = 0; c < n; ++c) s += (double) w[c] * last[c];
                    double v = s;
                    if (S.softcap > 0) v = S.softcap * std::tanh(v / S.softcap);
                    logits[r0 + i] = (float) v;
                }
            });
        }
        n_past += T;
        std::fprintf(stderr, "\rinkling_ref: %lld tokens in place   \n", (long long) n_past);
        return logits;
    }
};

std::vector<int32_t> read_ids(const char * path) {
    FILE * f = std::fopen(path, "rb");
    if (!f) die(std::string("cannot open ") + path);
    std::vector<int32_t> v;
    std::string num;
    int c;
    while ((c = std::fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') num.push_back((char) c);
        else if (!num.empty()) { v.push_back(std::atoi(num.c_str())); num.clear(); }
    }
    if (!num.empty()) v.push_back(std::atoi(num.c_str()));
    std::fclose(f);
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const char * model = nullptr, * ids_path = nullptr, * force_path = nullptr, * out_path = "inkling_ref.json", * dump_path = nullptr;
        int gen = 8, dump_token = -1, dump_step = 0, kv16 = 1;
        std::vector<int> dump_slots;
        bool swap = false;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() { if (i + 1 >= argc) die("missing value after " + a); return argv[++i]; };
            if (a == "--model") model = next();
            else if (a == "--ids") ids_path = next();
            else if (a == "--force") force_path = next();
            else if (a == "--gen") gen = std::atoi(next());
            else if (a == "--out") out_path = next();
            else if (a == "--dump") dump_path = next();
            else if (a == "--dump-slot") { for (const char * p = next(); *p;) { dump_slots.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } }
            else if (a == "--dump-token") dump_token = std::atoi(next());
            else if (a == "--dump-step") dump_step = std::atoi(next());
            else if (a == "--threads") g_threads = std::atoi(next());
            else if (a == "--kv-f16") kv16 = std::atoi(next());
            else if (a == "--swap-kv-msg") swap = true;
            else if (a == "--ggml-experts") { g_ggml_experts = true; ggml_cpu_init(); }
            else die("unknown option " + a);
        }
        if (!model || !ids_path) die("--model and --ids are required");
        Model m(model);
        Ref R(m);
        R.kv_f16 = kv16 != 0;
        R.swap_kv_msg = swap;
        R.load();
        FILE * dump_file = dump_path ? std::fopen(dump_path, "wb") : nullptr;
        R.dump.slots = dump_slots; R.dump.token = dump_token;
        const std::vector<int32_t> ids = read_ids(ids_path);
        std::vector<int32_t> forced;
        if (force_path) forced = read_ids(force_path);
        FILE * o = std::fopen(out_path, "wb");
        if (!o) die(std::string("cannot write ") + out_path);
        std::fprintf(o, "{\"prompt\":%zu,\"steps\":[", ids.size());
        std::vector<int32_t> batch = ids;
        for (int step = 0; step < gen; ++step) {
            R.dump.f = step == dump_step ? dump_file : nullptr;   // the dump is of forward call dump_step only
            const Vec lg = R.forward(batch);
            if (R.dump.f) { std::fclose(R.dump.f); R.dump.f = nullptr; dump_file = nullptr; }
            double mx = -1e300;
            for (float v : lg) mx = std::max(mx, (double) v);
            double z = 0;
            for (float v : lg) z += std::exp((double) v - mx);
            const double lz = mx + std::log(z);
            std::vector<int32_t> order(lg.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = (int32_t) i;
            std::partial_sort(order.begin(), order.begin() + 20, order.end(), [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
            const int32_t next = step < (int) forced.size() ? forced[step] : order[0];
            std::fprintf(o, "%s{\"argmax\":%d,\"fed\":%d,\"top\":[", step ? "," : "", order[0], next);
            for (int k = 0; k < 20; ++k) std::fprintf(o, "%s[%d,%.6f]", k ? "," : "", order[k], lg[order[k]] - lz);
            std::fprintf(o, "]}");
            std::fflush(o);
            std::fprintf(stderr, "inkling_ref: step %d argmax %d (fed %d)\n", step, order[0], next);
            batch = {next};
        }
        std::fprintf(o, "]}\n");
        std::fclose(o);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "inkling_ref: %s\n", e.what());
        return 1;
    }
}
