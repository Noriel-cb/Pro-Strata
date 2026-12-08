// include/strata/artifact/mtp_rt.hpp - the files `strata --mtp DIR` reads (Qwen3.8-Flash-Next's draft layer),
// made from a GGUF that carries the layer.  The `strata-mtp` program (src/artifact/mtp_main.cpp) is its command line.
//
// A C++ port of two of upstream's Python tools (PolyStrata v0.1.45-poly.1, VecSzn and contributors), which
// Pro-Strata left out with the others: tools/mtp_pack.py's Q2_0 expert quantizer (the scale searched per block) and
// tools/mtp_rt.py's layout (dense.txt, dense.bin, experts.bin).  Upstream made them from the BF16 checkpoint's 31
// `mtp.*` tensors (fetched by tools/mtp_fetch.py).  This reads a GGUF of the layer instead (Unsloth's
// mtp-Qwen3.8-Flash-Next-*.gguf: architecture qwen4exp, nextn_predict_layers 1, the layer as blk.<block_count - 1>),
// so every value is the GGUF's, dequantized, and then written as upstream wrote the checkpoint's:
//
//   routed experts                    Q2_0, the scale searched per 64 values (mtp_pack.py)   experts.bin
//   fc, attention, shared expert      Q8_0, ggml's reference rounding (mtp_rt.py)            dense.bin, kind q8_0
//   hyper-connections, both routers   BF16, nearest even                                     dense.bin, kind bf16
//   RMSNorm weights                   F32, as 1 + w (the engine's form, mtp_rt.py; a GGUF's   dense.bin, kind f32
//                                     already are)
//
// What a GGUF changes, and what is therefore a choice here.  The engine cannot tell the choices apart; the draft
// layer's acceptance can, so each is an option, and the defaults are what was measured (Steam Deck, 13 November 2026,
// Unsloth's Q4_K_M layer beside UD-IQ3_XXS, greedy, --spec 2, repeats off; docs/models/qwen38.md):
//
//   * eh_proj is fc_embedding and fc_hidden side by side ([2N, N]): --fc-order says which half is which.  The
//     embedding first, as vLLM's and llama.cpp's MTP graphs concatenate the two inputs: hidden-first accepted 0 of
//     159 drafts.
//   * llama.cpp's converter adds 1 to every weight whose name ends in `norm.weight` (conversion/qwen.py), so the
//     hyper-connection and q/k norms arrive as 1 + w and are written as they are (their mean is about 1.27, as the
//     main model's are).  The checkpoint's pre_fc_norm_embedding/hidden do not end so, but llama.cpp's MTP path
//     renames them to enorm/hnorm first, and `enorm.weight` does: they arrive as 1 + w too, and are written as
//     stored by default (59% and 70% of drafts accepted, against 52% and 50% with another 1 added: --prefc-plus-one).
//
// Not written: the indexer (the draft layer's attention is dense and never reads it), output.weight and token_embd
// (the draft layer uses the main model's), and draft_vocab.bin unless --draft-vocab names a file to copy.
#pragma once

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/artifact/pack.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace strata::mtp {

/// The engine's geometry for the layer's experts (include/strata/kernels/cpu/expert.hpp; mtp_layout_test holds the
/// two equal).  The tests make a smaller layer through Options.
constexpr int kH = 2560, kFF = 640, kNE = 512;
/// Each tensor's offset in dense.bin is a multiple of this, as mtp_rt.py wrote them.
constexpr uint64_t kAlign = 256;

// ---- a GGUF tensor's values --------------------------------------------------------------------------------------
/// `n` values of GGML type `type` at `raw` as float32: the float types exactly, the quantized ones through
/// dequant.hpp (transcribed from ggml; mtp_layout_test checks each against ggml's own to_float).  False for a type
/// this tool does not read, or a count that is not whole blocks.
inline bool to_f32(const uint8_t* raw, uint32_t type, uint64_t n, float* out) {
    int be = 0, bb = 0;
    if (!block_geometry(type, be, bb) || n % (uint64_t) be != 0) return false;
    if (type == 0) {
        std::memcpy(out, raw, (size_t) n * 4);
        return true;
    }
    if (type == 1 || type == 30) {
        for (uint64_t i = 0; i < n; ++i) {
            const uint16_t h = read_u16(raw + 2 * i);
            out[i] = type == 1 ? fp16_to_fp32(h) : bf16_to_fp32(h);
        }
        return true;
    }
    void (*block)(const uint8_t*, float*) = nullptr;
    switch (type) {
    case 2: block = dequantize_q4_0; break;
    case 6: block = dequantize_q5_0; break;
    case 7: block = dequantize_q5_1; break;
    case 8: block = dequantize_q8_0; break;
    case 11: block = dequantize_q3_K; break;
    case 12: block = dequantize_q4_K; break;
    case 13: block = dequantize_q5_K; break;
    case 14: block = dequantize_q6_K; break;
    case 20: block = dequantize_iq4_nl; break;
    case 23: block = dequantize_iq4_xs; break;
    case 42: block = dequantize_q2_0; break;
    default: return false;
    }
    for (uint64_t b = 0; b < n / (uint64_t) be; ++b) block(raw + b * (uint64_t) bb, out + b * (uint64_t) be);
    return true;
}

// ---- the three output forms --------------------------------------------------------------------------------------
/// 64 values as one Q2_0 block: fp16 d, then 16 bytes of 2-bit codes (code = q + 1 for q in {-1, 0, 1, 2}, four to a
/// byte from the low bits; dequant.hpp's dequantize_q2_0 reads it back).  Upstream's tools/mtp_pack.py q2_0(): d is
/// searched over 17 candidates, amax * {0.5, 0.53125, ..., 1.0}, and the one whose grid {-d, 0, d, 2d} fits the
/// block with the least squared error is kept (the first on a tie); ggml's reference takes d = amax and never uses
/// the +2 level.  The codes are then rounded against the STORED (fp16) d.  Rounding is nearest-even (numpy's rint);
/// each error term is float32 as numpy's was, summed in double where numpy summed float32, so the two can only pick
/// differently between candidates whose errors agree to float32's precision.  False on a value that is not finite,
/// or a scale fp16 cannot hold.
inline bool q2_0_block(const float* x, uint8_t* out) {
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) {
        if (!std::isfinite(x[i])) return false;
        amax = std::max(amax, std::fabs(x[i]));
    }
    double best_err = INFINITY;
    float best_d = 0.0f;
    for (int k = 0; k <= 16; ++k) {
        const float d = amax * (0.5f + 0.03125f * (float) k);   // np.linspace(0.5, 1.0, 17): every step exact
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        double err = 0.0;
        for (int i = 0; i < 64; ++i) {
            const float q = std::min(2.0f, std::max(-1.0f, std::nearbyint(x[i] * inv)));
            const float e = q * d - x[i];
            err += (double) e * (double) e;
        }
        if (err < best_err) {
            best_err = err;
            best_d = d;
        }
    }
    const uint16_t d16 = pack::fp32_to_fp16_rne(best_d);
    const float d = fp16_to_fp32(d16);
    if (!std::isfinite(d)) return false;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    out[0] = (uint8_t) (d16 & 0xffu);
    out[1] = (uint8_t) (d16 >> 8);
    std::memset(out + 2, 0, 16);
    for (int i = 0; i < 64; ++i) {
        const int q = (int) std::min(2.0f, std::max(-1.0f, std::nearbyint(x[i] * inv)));
        out[2 + i / 4] = (uint8_t) (out[2 + i / 4] | ((q + 1) << (2 * (i % 4))));
    }
    return true;
}

/// `n` values (a multiple of 32) as Q8_0 blocks: ggml's quantize_row_q8_0_ref, which mtp_rt.py reimplemented
/// (d = amax / 127 stored as fp16; each value times 1/d, the unrounded d, rounded half away from zero).  False on a
/// value that is not finite.
inline bool q8_0_row(const float* x, uint64_t n, uint8_t* out) {
    for (uint64_t b = 0; b < n / 32; ++b) {
        const float* v = x + 32 * b;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            if (!std::isfinite(v[i])) return false;
            amax = std::max(amax, std::fabs(v[i]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t d16 = pack::fp32_to_fp16_rne(d);
        uint8_t* o = out + 34 * b;
        o[0] = (uint8_t) (d16 & 0xffu);
        o[1] = (uint8_t) (d16 >> 8);
        for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::round(v[i] * id);
    }
    return true;
}

// ---- one routed expert -------------------------------------------------------------------------------------------
inline uint64_t expert_bytes(int h, int ff) { return 3ull * (uint64_t) h * (uint64_t) ff * 18 / 64; }

/// Where each part of an expert's blob starts (include/strata/kernels/cpu/expert.hpp's O_*).
struct BlobLayout {
    uint64_t row_gu, row_d, sc_gu, sc_d;   // code bytes per gate/up row and down row; scales per row
    uint64_t gu_codes, d_codes, gu_scales, d_scales;
    BlobLayout(int h, int ff)
        : row_gu((uint64_t) h / 4), row_d((uint64_t) ff / 4), sc_gu((uint64_t) h / 64), sc_d((uint64_t) ff / 64),
          gu_codes(0), d_codes(2ull * (uint64_t) ff * row_gu), gu_scales(d_codes + (uint64_t) h * row_d),
          d_scales(gu_scales + 2ull * (uint64_t) ff * sc_gu * 2) {}
};

/// One routed expert in the engine's blob layout (upstream's tools/mtp_rt.py blob_of): the gate and up rows
/// interleaved (row 2r is gate row r, 2r + 1 up row r), then the down rows; the codes of every row in one plane and
/// the fp16 scales in another:
///   [gate/up codes: 2FF rows x H/4 B][down codes: H rows x FF/4 B][gate/up scales: 2FF x H/64 x 2 B][down: H x FF/64 x 2 B]
/// `gate` and `up` are FF rows of H values and `down` H rows of FF values, row-major as a GGUF stores them; `blob`
/// takes expert_bytes(h, ff).  h and ff are multiples of 64.  False on a value that is not finite.
inline bool expert_blob(const float* gate, const float* up, const float* down, int h, int ff, uint8_t* blob) {
    const BlobLayout L(h, ff);
    uint8_t blk[18];
    for (int r = 0; r < 2 * ff; ++r) {
        const float* src = (r % 2 == 0 ? gate : up) + (uint64_t) (r / 2) * (uint64_t) h;
        for (uint64_t b = 0; b < L.sc_gu; ++b) {
            if (!q2_0_block(src + 64 * b, blk)) return false;
            std::memcpy(blob + L.gu_codes + (uint64_t) r * L.row_gu + 16 * b, blk + 2, 16);
            std::memcpy(blob + L.gu_scales + ((uint64_t) r * L.sc_gu + b) * 2, blk, 2);
        }
    }
    for (int r = 0; r < h; ++r) {
        const float* src = down + (uint64_t) r * (uint64_t) ff;
        for (uint64_t b = 0; b < L.sc_d; ++b) {
            if (!q2_0_block(src + 64 * b, blk)) return false;
            std::memcpy(blob + L.d_codes + (uint64_t) r * L.row_d + 16 * b, blk + 2, 16);
            std::memcpy(blob + L.d_scales + ((uint64_t) r * L.sc_d + b) * 2, blk, 2);
        }
    }
    return true;
}

/// The blob's values back as rows (gate and up FF x H, down H x FF): the inverse of expert_blob's placement, for the
/// report below and the tests.
inline void blob_values(const uint8_t* blob, int h, int ff, float* gate, float* up, float* down) {
    const BlobLayout L(h, ff);
    uint8_t blk[18];
    for (int r = 0; r < 2 * ff; ++r) {
        float* dst = (r % 2 == 0 ? gate : up) + (uint64_t) (r / 2) * (uint64_t) h;
        for (uint64_t b = 0; b < L.sc_gu; ++b) {
            std::memcpy(blk, blob + L.gu_scales + ((uint64_t) r * L.sc_gu + b) * 2, 2);
            std::memcpy(blk + 2, blob + L.gu_codes + (uint64_t) r * L.row_gu + 16 * b, 16);
            dequantize_q2_0(blk, dst + 64 * b);
        }
    }
    for (int r = 0; r < h; ++r) {
        float* dst = down + (uint64_t) r * (uint64_t) ff;
        for (uint64_t b = 0; b < L.sc_d; ++b) {
            std::memcpy(blk, blob + L.d_scales + ((uint64_t) r * L.sc_d + b) * 2, 2);
            std::memcpy(blk + 2, blob + L.d_codes + (uint64_t) r * L.row_d + 16 * b, 16);
            dequantize_q2_0(blk, dst + 64 * b);
        }
    }
}

// ---- the tensors the engine reads (src/core/mtp.cpp) ------------------------------------------------------------
enum class Kind { Q8, BF16, F32 };
inline const char* kind_name(Kind k) { return k == Kind::Q8 ? "q8_0" : k == Kind::BF16 ? "bf16" : "f32"; }

struct Entry {
    const char* gguf;     ///< the name after `blk.<layer>.`
    const char* engine;   ///< the name in dense.txt (the checkpoint's, without `mtp.` and `layers.0.`)
    Kind kind;
    bool prefc;           ///< pre_fc_norm_embedding/hidden: --prefc-plus-one applies
};

/// The 24 tensors taken as they are (the 25th and 26th, fc_embedding and fc_hidden, are eh_proj's two halves).
inline const std::vector<Entry>& entries() {
    static const std::vector<Entry> e = {
        {"attn_q.weight", "self_attn.q_proj.weight", Kind::Q8, false},
        {"attn_k.weight", "self_attn.k_proj.weight", Kind::Q8, false},
        {"attn_v.weight", "self_attn.v_proj.weight", Kind::Q8, false},
        {"attn_output.weight", "self_attn.o_proj.weight", Kind::Q8, false},
        {"attn_q_norm.weight", "self_attn.q_norm.weight", Kind::F32, false},
        {"attn_k_norm.weight", "self_attn.k_norm.weight", Kind::F32, false},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight", Kind::Q8, false},
        {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight", Kind::Q8, false},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight", Kind::Q8, false},
        {"ffn_gate_inp.weight", "mlp.gate.weight", Kind::BF16, false},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", Kind::BF16, false},
        {"hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", Kind::F32, false},
        {"hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_down.weight", Kind::BF16, false},
        {"hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", Kind::BF16, false},
        {"hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight", Kind::BF16, false},
        {"hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", Kind::F32, false},
        {"hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_down.weight", Kind::BF16, false},
        {"hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", Kind::BF16, false},
        {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", Kind::BF16, false},
        {"nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight", Kind::F32, false},
        {"nextn.hc_head_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", Kind::BF16, false},
        {"nextn.hc_head_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", Kind::BF16, false},
        {"nextn.enorm.weight", "pre_fc_norm_embedding.weight", Kind::F32, true},
        {"nextn.hnorm.weight", "pre_fc_norm_hidden.weight", Kind::F32, true},
    };
    return e;
}

// ---- making the directory ----------------------------------------------------------------------------------------
struct Options {
    std::string gguf;          ///< the GGUF that carries the layer (any shard of it)
    std::string out;           ///< the directory to write (made when missing; refused when it holds these files)
    std::string draft_vocab;   ///< a token subset to copy as draft_vocab.bin (int32 ids), or "" for none
    bool hidden_first = false; ///< --fc-order hidden-first: eh_proj's first half is fc_hidden
    bool prefc_plus_one = false;///< --prefc-plus-one on: add 1 to pre_fc_norm_embedding/hidden (llama.cpp did)
    int threads = 0;           ///< experts quantized at once (0 = the CPU's threads)
    int h = kH, ff = kFF, ne = kNE;   ///< the experts' geometry the GGUF must have
};

/// The files make_rt writes, dense.txt last: a directory without it is not one the engine opens.
inline const std::vector<std::string>& outputs() {
    static const std::vector<std::string> o = {"experts.bin", "dense.bin", "draft_vocab.bin", "strata-mtp.json",
                                               "dense.txt"};
    return o;
}

namespace detail {
struct Source {
    const TensorInfo* t = nullptr;
    const uint8_t* raw = nullptr;
};

inline bool find(const GgufModel& m, const std::string& name, Source& s, std::string& err) {
    size_t shard = 0;
    s.t = m.find(name, &shard);
    if (s.t == nullptr) {
        err = "the GGUF has no " + name;
        return false;
    }
    if (!m.in_bounds(*s.t, shard)) {
        err = name + " (" + std::string(s.t->type_name()) + ") lies outside its file or has a type this tool cannot size";
        return false;
    }
    s.raw = m.shard(shard).tensor_data(*s.t);
    return true;
}

inline uint64_t meta_u(const GgufFile& g, const std::string& key, bool& ok) {
    const MetaValue* v = g.get(key);
    ok = v != nullptr && v->is_num();
    return ok ? v->u : 0;
}

struct Tmp {   // the .tmp files a failed run leaves nothing of
    std::filesystem::path dir;
    std::vector<std::string> names;
    bool keep = false;
    ~Tmp() {
        if (keep) return;
        std::error_code ignored;
        for (const auto& n : names) std::filesystem::remove(dir / (n + ".tmp"), ignored);
    }
};

inline std::string fmt(const char* f, double a) {
    char b[64];
    std::snprintf(b, sizeof b, f, a);
    return b;
}
}  // namespace detail

/// Writes o.out: dense.txt, dense.bin, experts.bin, strata-mtp.json and (with o.draft_vocab) draft_vocab.bin.  Each
/// file is written as <name>.tmp and renamed when every one is complete, dense.txt last; on any error nothing is
/// renamed and the .tmp files are removed.  `log` gets what was written; `err` why it was not.
inline bool make_rt(const Options& o, std::string& log, std::string& err) {
    namespace fs = std::filesystem;
    using detail::Source;
    try {
        const GgufModel m = GgufModel::open(o.gguf);
        const MetaValue* arch = m.meta().get("general.architecture");
        if (arch == nullptr || arch->s != "qwen4exp") {
            err = "not a qwen4exp draft layer: general.architecture is " +
                  (arch == nullptr ? std::string("missing") : "'" + arch->s + "'") + ", not 'qwen4exp'";
            return false;
        }
        // Auto-detect expert geometry from GGUF metadata when caller kept the default QFN constants.
        int eff_h = o.h, eff_ff = o.ff, eff_ne = o.ne;
        if (o.h == kH && o.ff == kFF && o.ne == kNE) {
            bool ok_h = false, ok_ff = false, ok_ne = false;
            const uint64_t mh = detail::meta_u(m.meta(), "qwen4exp.embedding_length", ok_h);
            const uint64_t mff = detail::meta_u(m.meta(), "qwen4exp.expert_feed_forward_length", ok_ff);
            const uint64_t mne = detail::meta_u(m.meta(), "qwen4exp.expert_count", ok_ne);
            if (ok_h && mh > 0) {
                if (mh > (uint64_t) INT_MAX) { err = "qwen4exp.embedding_length exceeds INT_MAX"; return false; }
                eff_h = (int) mh;
            }
            if (ok_ff && mff > 0) {
                if (mff > (uint64_t) INT_MAX) { err = "qwen4exp.expert_feed_forward_length exceeds INT_MAX"; return false; }
                eff_ff = (int) mff;
            }
            if (ok_ne && mne > 0) {
                if (mne > (uint64_t) INT_MAX) { err = "qwen4exp.expert_count exceeds INT_MAX"; return false; }
                eff_ne = (int) mne;
            }
        }
        if (eff_h <= 0 || eff_ff <= 0 || eff_ne <= 0 || eff_h % 64 != 0 || eff_ff % 64 != 0) {
            err = "the expert geometry must be positive multiples of 64";
            return false;
        }
        bool ok_b = false, ok_n = false, ok_hc = false, ok_lr = false;
        const uint64_t blocks = detail::meta_u(m.meta(), "qwen4exp.block_count", ok_b);
        const uint64_t nextn = detail::meta_u(m.meta(), "qwen4exp.nextn_predict_layers", ok_n);
        if (!ok_b || !ok_n || nextn == 0 || nextn > blocks) {
            err = "the GGUF carries no draft layer (qwen4exp.nextn_predict_layers is missing or 0)";
            return false;
        }
        const uint64_t hc_cnt = detail::meta_u(m.meta(), "qwen4exp.hyper_connection.count", ok_hc);
        const uint64_t hc_lr_v = detail::meta_u(m.meta(), "qwen4exp.hyper_connection.low_rank", ok_lr);
        const uint64_t hc = (ok_hc && hc_cnt > 0) ? hc_cnt : 4;
        const uint64_t hc_lr = (ok_lr && hc_lr_v > 0) ? hc_lr_v : (uint64_t) (eff_h / 8);
        if (hc > (1ull << 20) || hc_lr > (1ull << 20)) {
            err = "hyper_connection dimensions are out of range";
            return false;
        }
        const uint64_t layer = blocks - nextn;   // the first draft layer: the engine has one
        const std::string pre = "blk." + std::to_string(layer) + ".";

        // every source, found and sized before anything is written
        Source gate, up, down, eh;
        if (!detail::find(m, pre + "ffn_gate_exps.weight", gate, err) ||
            !detail::find(m, pre + "ffn_up_exps.weight", up, err) ||
            !detail::find(m, pre + "ffn_down_exps.weight", down, err) ||
            !detail::find(m, pre + "nextn.eh_proj.weight", eh, err))
            return false;
        // Support both separate (QFN: hc_*_down + hc_*_inject) and fused (Qwen4: hc_*_down_inject) tensors.
        struct DenseSlice {
            Source src;
            uint64_t row_off = 0;   // byte offset into src.raw
            uint64_t cols = 0;
            uint64_t rows = 0;
        };
        std::vector<DenseSlice> dense(entries().size());
        auto find_slice = [&](size_t i, const Entry& e) -> bool {
            Source s;
            std::string tmp_err;
            if (detail::find(m, pre + e.gguf, s, tmp_err)) {
                const uint64_t n = s.t->elements();
                const uint64_t cols = e.kind == Kind::F32 ? n : s.t->shape[0];
                dense[i] = {s, 0, cols, n / cols};
                return true;
            }
            const std::string gname(e.gguf);
            const char* fused = nullptr;
            bool second_half = false;
            if (gname == "hc_attn_down.weight")        { fused = "hc_attn_down_inject.weight"; second_half = false; }
            else if (gname == "hc_attn_inject.weight") { fused = "hc_attn_down_inject.weight"; second_half = true; }
            else if (gname == "hc_ffn_down.weight")    { fused = "hc_ffn_down_inject.weight"; second_half = false; }
            else if (gname == "hc_ffn_inject.weight")  { fused = "hc_ffn_down_inject.weight"; second_half = true; }
            if (fused != nullptr && detail::find(m, pre + fused, s, tmp_err)) {
                int be = 0, bb = 0;
                if (s.t->shape.size() == 2 && s.t->shape[1] == hc_lr + hc &&
                    block_geometry(s.t->type, be, bb) && s.t->shape[0] % (uint64_t) be == 0) {
                    const uint64_t blocks_per_row = s.t->shape[0] / (uint64_t) be;
                    if (blocks_per_row > UINT64_MAX / (uint64_t) bb) {
                        err = "fused dense tensor row byte size overflow";
                        return false;
                    }
                    const uint64_t rb = blocks_per_row * (uint64_t) bb;
                    if (rb > 0 && (hc_lr + hc) > UINT64_MAX / rb) {
                        err = "fused dense tensor slice byte offset overflow";
                        return false;
                    }
                    dense[i] = {s, second_half ? hc_lr * rb : 0, s.t->shape[0], second_half ? hc : hc_lr};
                    return true;
                }
            }
            err = tmp_err;
            return false;
        };
        for (size_t i = 0; i < entries().size(); ++i)
            if (!find_slice(i, entries()[i])) return false;
        const auto shape_is = [](const TensorInfo& t, std::vector<uint64_t> want) { return t.shape == want; };
        const uint64_t H = (uint64_t) eff_h, FF = (uint64_t) eff_ff, NE = (uint64_t) eff_ne;
        if (!shape_is(*gate.t, {H, FF, NE}) || !shape_is(*up.t, {H, FF, NE}) || !shape_is(*down.t, {FF, H, NE})) {
            err = "the experts are not the engine's geometry (gate/up [" + std::to_string(H) + ", " + std::to_string(FF) +
                  ", " + std::to_string(NE) + "], down [" + std::to_string(FF) + ", " + std::to_string(H) + ", " +
                  std::to_string(NE) + "])";
            return false;
        }
        if (eh.t->shape.size() != 2 || eh.t->shape[0] != 2 * eh.t->shape[1] || eh.t->shape[1] % 32 != 0) {
            err = "nextn.eh_proj.weight is not [2N, N] with N a multiple of 32";
            return false;
        }
        const uint64_t N = eh.t->shape[1];
        for (size_t i = 0; i < entries().size(); ++i) {
            const Entry& e = entries()[i];
            if (e.kind == Kind::Q8 && dense[i].cols % 32 != 0) {
                err = pre + e.gguf + ": its rows (" + std::to_string(dense[i].cols) + " values) are not whole Q8_0 blocks";
                return false;
            }
            const bool enorm = std::string(e.gguf) == "nextn.enorm.weight";   // the embedding's norm: N values
            if (enorm && dense[i].rows * dense[i].cols != N) {
                err = pre + e.gguf + " has " + std::to_string(dense[i].rows * dense[i].cols) + " values, not eh_proj's N = " + std::to_string(N);
                return false;
            }
        }
        std::vector<uint8_t> vocab;
        if (!o.draft_vocab.empty()) {
            std::ifstream f(o.draft_vocab, std::ios::binary);
            if (!f) {
                err = "cannot read --draft-vocab " + o.draft_vocab;
                return false;
            }
            vocab.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            if (vocab.empty() || vocab.size() % 4 != 0) {
                err = "--draft-vocab " + o.draft_vocab + " is not a list of int32 token ids";
                return false;
            }
            for (size_t i = 0; i < vocab.size(); i += 4) {
                int32_t id;
                std::memcpy(&id, vocab.data() + i, 4);
                if (id < 0) {
                    err = "--draft-vocab " + o.draft_vocab + " holds a negative token id";
                    return false;
                }
            }
        }

        // the directory: made when missing, refused when it already holds what this writes
        const fs::path dir(o.out);
        fs::create_directories(dir);
        for (const auto& n : outputs())
            if (fs::exists(dir / n) || fs::exists(dir / (n + ".tmp"))) {
                err = (dir / n).string() + " (or its .tmp) is already there: remove it or choose another --out";
                return false;
            }
        detail::Tmp tmp;
        tmp.dir = dir;

        // ---- experts.bin: the routed experts, quantized a few at a time and written in order
        const uint64_t blob = expert_bytes(eff_h, eff_ff);
        const uint64_t g_stride = tensor_payload_bytes(*gate.t) / NE, u_stride = tensor_payload_bytes(*up.t) / NE,
                       d_stride = tensor_payload_bytes(*down.t) / NE;
        const int T = std::max(1, o.threads > 0 ? o.threads : (int) std::thread::hardware_concurrency());
        double err2 = 0, ref2 = 0;   // the first experts' reconstruction error, reported as mtp_pack.py did
        {
            tmp.names.push_back("experts.bin");
            std::ofstream f(dir / "experts.bin.tmp", std::ios::binary | std::ios::trunc);
            if (!f) {
                err = "cannot write " + (dir / "experts.bin.tmp").string();
                return false;
            }
            const size_t rows = (size_t) (H * FF);
            std::vector<std::vector<float>> g(T, std::vector<float>(rows)), u(T, std::vector<float>(rows)),
                d(T, std::vector<float>(rows));
            std::vector<std::vector<uint8_t>> b(T, std::vector<uint8_t>((size_t) blob));
            std::vector<int> ok(T);
            std::vector<double> e2(T), r2(T);
            for (uint64_t e0 = 0; e0 < NE; e0 += (uint64_t) T) {
                const int n = (int) std::min<uint64_t>((uint64_t) T, NE - e0);
                std::vector<std::thread> pool;
                for (int k = 0; k < n; ++k)
                    pool.emplace_back([&, k] {
                        const uint64_t e = e0 + (uint64_t) k;
                        ok[k] = to_f32(gate.raw + e * g_stride, gate.t->type, H * FF, g[k].data()) &&
                                to_f32(up.raw + e * u_stride, up.t->type, H * FF, u[k].data()) &&
                                to_f32(down.raw + e * d_stride, down.t->type, H * FF, d[k].data()) &&
                                expert_blob(g[k].data(), u[k].data(), d[k].data(), eff_h, eff_ff, b[k].data());
                        e2[k] = r2[k] = 0;
                        if (ok[k] && e < 8) {
                            std::vector<float> bg(rows), bu(rows), bd(rows);
                            blob_values(b[k].data(), eff_h, eff_ff, bg.data(), bu.data(), bd.data());
                            for (size_t i = 0; i < rows; ++i) {
                                const double x[3] = {g[k][i], u[k][i], d[k][i]}, y[3] = {bg[i], bu[i], bd[i]};
                                for (int j = 0; j < 3; ++j) {
                                    e2[k] += (y[j] - x[j]) * (y[j] - x[j]);
                                    r2[k] += x[j] * x[j];
                                }
                            }
                        }
                    });
                for (auto& th : pool) th.join();
                for (int k = 0; k < n; ++k) {
                    if (!ok[k]) {
                        err = "expert " + std::to_string(e0 + (uint64_t) k) + ": a type this tool cannot read (" +
                              gate.t->type_name() + "/" + up.t->type_name() + "/" + down.t->type_name() +
                              ") or a value that is not finite";
                        return false;
                    }
                    f.write((const char*) b[k].data(), (std::streamsize) blob);
                    err2 += e2[k];
                    ref2 += r2[k];
                }
                if ((e0 / (uint64_t) T) % 16 == 0 || e0 + (uint64_t) n == NE)
                    std::fprintf(stderr, "strata-mtp: experts %llu of %llu\n", (unsigned long long) (e0 + (uint64_t) n),
                                 (unsigned long long) NE);
            }
            f.flush();
            if (!f) {
                err = "writing " + (dir / "experts.bin.tmp").string() + " failed";
                return false;
            }
        }
        log += "experts.bin: " + std::to_string(NE) + " experts x " + std::to_string(blob) + " B (Q2_0 from " +
               gate.t->type_name() + "/" + up.t->type_name() + "/" + down.t->type_name() +
               "); relative RMS error over the first " + std::to_string(std::min<uint64_t>(8, NE)) + " experts " +
               detail::fmt("%.4f", ref2 > 0 ? std::sqrt(err2 / ref2) : 0.0) + "\n";

        // ---- dense.bin and dense.txt
        std::string index;
        uint64_t off = 0;
        {
            tmp.names.push_back("dense.bin");
            std::ofstream f(dir / "dense.bin.tmp", std::ios::binary | std::ios::trunc);
            if (!f) {
                err = "cannot write " + (dir / "dense.bin.tmp").string();
                return false;
            }
            const auto put = [&](const std::string& name, Kind kind, uint64_t rows, uint64_t cols,
                                 const std::vector<uint8_t>& bytes) {
                const uint64_t pad = (kAlign - off % kAlign) % kAlign;
                const std::vector<char> zero((size_t) pad, 0);
                f.write(zero.data(), (std::streamsize) pad);
                off += pad;
                f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
                index += name + " " + kind_name(kind) + " " + std::to_string(rows) + " " + std::to_string(cols) + " " +
                         std::to_string(off) + " " + std::to_string(bytes.size()) + "\n";
                off += bytes.size();
            };
            const auto encode = [&](const std::string& what, Kind kind, const float* v, uint64_t rows, uint64_t cols,
                                    std::vector<uint8_t>& bytes) -> bool {
                const uint64_t n = rows * cols;
                if (kind == Kind::Q8) {
                    bytes.assign((size_t) (n / 32 * 34), 0);
                    if (q8_0_row(v, n, bytes.data())) return true;
                } else if (kind == Kind::BF16) {
                    bytes.resize((size_t) n * 2);
                    bool finite = true;
                    for (uint64_t i = 0; i < n; ++i) {
                        finite = finite && std::isfinite(v[i]);
                        const uint16_t h = pack::fp32_to_bf16_rne(v[i]);
                        std::memcpy(bytes.data() + 2 * i, &h, 2);
                    }
                    if (finite) return true;
                } else {
                    bytes.resize((size_t) n * 4);
                    bool finite = true;
                    for (uint64_t i = 0; i < n; ++i) finite = finite && std::isfinite(v[i]);
                    std::memcpy(bytes.data(), v, (size_t) n * 4);
                    if (finite) return true;
                }
                err = what + ": a value that is not finite";
                return false;
            };
            std::vector<float> v;
            std::vector<uint8_t> bytes;
            // fc_embedding and fc_hidden: eh_proj's rows are [first half | second half] of 2N inputs
            {
                v.resize((size_t) (2 * N * N));
                if (!to_f32(eh.raw, eh.t->type, 2 * N * N, v.data())) {
                    err = pre + "nextn.eh_proj.weight: type " + eh.t->type_name() + " is not one this tool reads";
                    return false;
                }
                std::vector<float> half((size_t) (N * N));
                for (int part = 0; part < 2; ++part) {
                    for (uint64_t r = 0; r < N; ++r)
                        std::memcpy(half.data() + r * N, v.data() + r * 2 * N + (uint64_t) part * N, (size_t) N * 4);
                    const bool embedding = (part == 0) != o.hidden_first;
                    const std::string name = embedding ? "fc_embedding.weight" : "fc_hidden.weight";
                    if (!encode(pre + "nextn.eh_proj.weight", Kind::Q8, half.data(), N, N, bytes)) return false;
                    put(name, Kind::Q8, N, N, bytes);
                }
            }
            for (size_t i = 0; i < entries().size(); ++i) {
                const Entry& e = entries()[i];
                const DenseSlice& ds = dense[i];
                const TensorInfo& t = *ds.src.t;
                const uint64_t cols = ds.cols, rows = ds.rows, n = rows * cols;
                v.resize((size_t) n);
                if (!to_f32(ds.src.raw + ds.row_off, t.type, n, v.data())) {
                    err = pre + e.gguf + ": type " + t.type_name() + " is not one this tool reads";
                    return false;
                }
                if (e.prefc && o.prefc_plus_one)
                    for (auto& x : v) x += 1.0f;
                if (!encode(pre + e.gguf, e.kind, v.data(), rows, cols, bytes)) return false;
                put(e.engine, e.kind, rows, cols, bytes);
            }
            f.flush();
            if (!f) {
                err = "writing " + (dir / "dense.bin.tmp").string() + " failed";
                return false;
            }
        }
        log += "dense.bin: " + std::to_string(off) + " B, " + std::to_string(entries().size() + 2) + " tensors from " +
               pre + "*\n" + index;

        // ---- draft_vocab.bin, strata-mtp.json, dense.txt
        std::string werr;
        if (!vocab.empty()) {
            tmp.names.push_back("draft_vocab.bin");
            const std::string text(vocab.begin(), vocab.end());
            if (!pack::write_file(dir / "draft_vocab.bin.tmp", text, werr)) {
                err = werr;
                return false;
            }
            log += "draft_vocab.bin: " + std::to_string(vocab.size() / 4) + " token ids from " + o.draft_vocab + "\n";
        }
        std::error_code ec;
        const uint64_t src_size = fs::file_size(o.gguf, ec);
        const std::string stamp =
            "{\n  \"tool\": \"strata-mtp\",\n  \"source\": " + pack::json_str(fs::path(o.gguf).filename().string()) +
            ",\n  \"source_bytes\": " + std::to_string(ec ? 0 : src_size) + ",\n  \"layer\": " + std::to_string(layer) +
            ",\n  \"fc_order\": \"" + (o.hidden_first ? "hidden-first" : "embedding-first") +
            "\",\n  \"prefc_plus_one\": " + (o.prefc_plus_one ? "true" : "false") +
            ",\n  \"experts\": \"q2_0, scale searched per 64 values\",\n  \"draft_vocab\": " +
            (vocab.empty() ? std::string("null") : pack::json_str(fs::path(o.draft_vocab).filename().string())) + "\n}\n";
        tmp.names.push_back("strata-mtp.json");
        tmp.names.push_back("dense.txt");
        if (!pack::write_file(dir / "strata-mtp.json.tmp", stamp, werr) ||
            !pack::write_file(dir / "dense.txt.tmp", index, werr)) {
            err = werr;
            return false;
        }
        for (const auto& n : outputs()) {   // dense.txt is last in outputs()
            if (!fs::exists(dir / (n + ".tmp"))) continue;
            fs::rename(dir / (n + ".tmp"), dir / n, ec);
            if (ec) {
                err = "cannot rename " + (dir / (n + ".tmp")).string() + ": " + ec.message();
                return false;
            }
        }
        tmp.keep = true;
        log += "wrote " + dir.string() + " (fc order " + (o.hidden_first ? "hidden-first" : "embedding-first") +
               ", pre-fc norms " + (o.prefc_plus_one ? "1 + w" : "as stored") + ")\n";
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

}  // namespace strata::mtp
