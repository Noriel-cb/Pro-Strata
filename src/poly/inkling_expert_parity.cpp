// src/poly/inkling_expert_parity.cpp - Inkling 2's routed experts on the card (native_mmvq of NVFP4, then
// ink::situ_rows with the expert's gate|up scale) and on the CPU (cpu_experts with SITU), each against a
// double-precision expert over ggml's dequantized weights.  Two copies of an expert in one launch (native_mmvq_slots)
// must give the bits one gives.
//
// A BF16 layer's expert (H1, Engine::moe() for a bf16_card layer): the input and the activation rounded to BF16, as the
// CPU's product takes them, gate|up and down by gemv_bf16_warp(); against the CPU's under 1e-3.
//
//   poly_ink_expert_parity MODEL.gguf [--no-scale | --no-round]
//
// --no-scale: the card leaves the scale out.  That run must FAIL: it shows the check can see a missing scale.
// --no-round: the BF16 experts on the card leave both roundings out.  That run must FAIL as well.
#include "cpu_experts.hpp"
#include "inkling2_kernels.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata;

void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

std::vector<float> dequant(uint32_t type, const uint8_t* w, int n_in, int rows) {
    std::vector<float> out((size_t) rows * n_in);
    ggml_get_type_traits((ggml_type) type)->to_float(w, out.data(), (int64_t) rows * n_in);
    return out;
}

std::vector<double> matvec(const std::vector<float>& w, const std::vector<double>& x, int n_in, int rows) {
    std::vector<double> y((size_t) rows);
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int i = 0; i < n_in; ++i) acc += (double) w[(size_t) r * n_in + i] * x[(size_t) i];
        y[(size_t) r] = acc;
    }
    return y;
}

double rel_error(const float* got, const std::vector<double>& want) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        num += ((double) got[i] - want[i]) * ((double) got[i] - want[i]);
        den += want[i] * want[i];
    }
    return std::sqrt(num / den);
}

double meta_num(const GgufFile& g, const std::string& key) {
    const MetaValue* v = g.get(key);
    if (!v) throw std::runtime_error("the GGUF has no " + key);
    return v->num();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 ||
        (argc == 3 && std::strcmp(argv[2], "--no-scale") != 0 && std::strcmp(argv[2], "--no-round") != 0)) {
        std::fprintf(stderr, "usage: poly_ink_expert_parity MODEL.gguf [--no-scale | --no-round]\n");
        return 2;
    }
    const bool no_scale = argc == 3 && std::strcmp(argv[2], "--no-scale") == 0;
    const bool no_round = argc == 3 && std::strcmp(argv[2], "--no-round") == 0;
    try {
        GgufFile g(argv[1]);
        poly::ExpertSitu situ;
        // the keys' prefix is the file's architecture: inkling2 (Unsloth's looped layout) or inkling2_loop (mainline's)
        const MetaValue* arch = g.get("general.architecture");
        const std::string pre = (arch ? arch->s : std::string("inkling2")) + ".";
        situ.beta = (float) meta_num(g, pre + "activation.situ_beta");
        situ.linear_beta = (float) meta_num(g, pre + "activation.situ_linear_beta");
        std::printf("SITU beta %g, linear beta %g%s\n", situ.beta, situ.linear_beta,
                    no_scale   ? "; the card leaves the scale out (must FAIL)"
                    : no_round ? "; the BF16 experts on the card leave the roundings out (must FAIL)"
                               : "");

        std::mt19937 rng(1234);
        std::normal_distribution<float> small(0.f, 0.05f);
        cudaStream_t st = nullptr;
        ck(cudaStreamCreate(&st));
        poly::Workers workers(8);
        bool ok = true;
        int card_checked = 0, bf16_checked = 0, bf16_layers = 0;   // bf16_layers: tested layers with BF16 experts
        for (int il : {0, 7, 13, 19, 20, 23}) {
            const std::string b = "blk." + std::to_string(il) + ".";
            const TensorInfo* tgu = g.find(b + "ffn_gate_up_exps.weight");
            const TensorInfo* td = g.find(b + "ffn_down_exps.weight");
            const TensorInfo* ts = g.find(b + "ffn_gate_up_exps.scale");
            if (!tgu || !td) throw std::runtime_error(b + ": no fused experts");
            const int n_embd = (int) tgu->shape[0], n_ff = (int) tgu->shape[1] / 2, n_expert = (int) tgu->shape[2];
            const size_t gu_bytes = tensor_payload_bytes(*tgu) / (size_t) n_expert,
                         d_bytes = tensor_payload_bytes(*td) / (size_t) n_expert, half = gu_bytes / 2;
            std::vector<float> scale((size_t) n_expert, 1.f);
            if (ts) std::memcpy(scale.data(), g.tensor_data(*ts), scale.size() * sizeof(float));
            // the card takes this layer's types only where the engine would (Engine::card_expert_type, Inkling 2)
            const bool card = (tgu->type == 40 || kernels::native_mmvq_supported((int) tgu->type)) &&
                              (td->type == 40 || kernels::native_mmvq_supported((int) td->type));
            // H1: a BF16 layer's experts on the card, as a bf16_card layer's cached ones answer (Engine::moe())
            const bool bf16 = !card && tgu->type == GGML_TYPE_BF16 && td->type == GGML_TYPE_BF16;
            bf16_layers += bf16;

            std::vector<float> x((size_t) n_embd);
            for (float& v : x) v = small(rng);
            for (int i = 0; i < n_embd; i += 97) x[(size_t) i] *= 20.f;
            const std::vector<double> xd(x.begin(), x.end());

            float *d_x = nullptr, *d_gu = nullptr, *d_h = nullptr, *d_out = nullptr;
            void *d_xq = nullptr, *d_hq = nullptr;
            uint8_t* d_w = nullptr;
            const size_t hq_bytes = kernels::native_q8_1_bytes(n_ff);
            float* d_xr = nullptr;   // H1: the input as BF16
            if (bf16) {
                ck(cudaMalloc(&d_x, (size_t) n_embd * 4));
                ck(cudaMalloc(&d_xr, (size_t) n_embd * 4));
                ck(cudaMalloc(&d_gu, (size_t) 2 * n_ff * 4));
                ck(cudaMalloc(&d_h, (size_t) n_ff * 4));
                ck(cudaMalloc(&d_out, (size_t) n_embd * 4));
                ck(cudaMalloc(&d_w, gu_bytes + d_bytes + 256));
                ck(cudaMemcpy(d_x, x.data(), (size_t) n_embd * 4, cudaMemcpyHostToDevice));
            }
            if (card) {
                ck(cudaMalloc(&d_x, (size_t) n_embd * 4));
                ck(cudaMalloc(&d_gu, (size_t) 4 * n_ff * 4));
                ck(cudaMalloc(&d_h, (size_t) 2 * n_ff * 4));
                ck(cudaMalloc(&d_out, (size_t) 2 * n_embd * 4));
                ck(cudaMalloc(&d_xq, kernels::native_q8_1_bytes(n_embd)));
                ck(cudaMalloc(&d_hq, 2 * hq_bytes));
                ck(cudaMalloc(&d_w, gu_bytes + d_bytes + 256));
                ck(cudaMemcpy(d_x, x.data(), (size_t) n_embd * 4, cudaMemcpyHostToDevice));
                kernels::native_quantize_q8_1(d_x, d_xq, n_embd, 1, st);
            }
            for (int e : {0, n_expert / 2 - 1, n_expert - 1}) {
                const uint8_t* gu = g.tensor_data(*tgu) + (size_t) e * gu_bytes;
                const uint8_t* down = g.tensor_data(*td) + (size_t) e * d_bytes;
                const float s = scale[(size_t) e];
                const std::vector<float> wgu = dequant(tgu->type, gu, n_embd, 2 * n_ff);
                const std::vector<double> guv = matvec(wgu, xd, n_embd, 2 * n_ff);
                std::vector<double> h((size_t) n_ff);
                for (int i = 0; i < n_ff; ++i) {
                    const double gg = guv[(size_t) i] * s, uu = guv[(size_t) (n_ff + i)] * s;
                    const double a = situ.beta * std::tanh(gg / situ.beta) / (1.0 + std::exp(-gg));
                    const double l = situ.linear_beta > 0 ? situ.linear_beta * std::tanh(uu / situ.linear_beta) : uu;
                    h[(size_t) i] = a * l;
                }
                const std::vector<double> want = matvec(dequant(td->type, down, n_ff, n_embd), h, n_ff, n_embd);

                std::vector<float> cpu((size_t) n_embd), dev((size_t) n_embd);
                poly::CpuExpert ce{gu, gu + half, down, 1.f};
                ce.gu_scale = s;
                poly::cpu_experts(workers, &ce, 1, 1, (int) tgu->type, (int) tgu->type, (int) td->type, n_embd, n_ff,
                                  x.data(), 0.f, false, cpu.data(), nullptr, nullptr, nullptr, &situ);
                const double e_cpu = rel_error(cpu.data(), want);
                double e_gpu = -1, e_cc = -1;   // e_cc: the card against the CPU
                const char* together = "";
                bool same = true;
                if (bf16) {   // H1: Engine::moe()'s launches for a cached expert of a bf16_card layer
                    ck(cudaMemcpy(d_w, gu, gu_bytes, cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(d_w + gu_bytes, down, d_bytes, cudaMemcpyHostToDevice));
                    poly::ink::SituGroups sg{};
                    sg.n = 1;
                    sg.start[1] = 1;
                    sg.scale[0] = no_scale ? 1.f : s;
                    ck(cudaMemcpyAsync(d_xr, d_x, (size_t) n_embd * 4, cudaMemcpyDeviceToDevice, st));
                    if (!no_round) poly::round_bf16(d_xr, (size_t) n_embd, st);
                    poly::gemv_bf16_warp((const uint16_t*) d_w, d_xr, d_gu, n_embd, 2 * n_ff, 2 * n_ff, 1, st);
                    poly::ink::situ_rows(d_gu, d_h, n_ff, 1, sg, situ.beta, situ.linear_beta, st);
                    if (!no_round) poly::round_bf16(d_h, (size_t) n_ff, st);
                    poly::gemv_bf16_warp((const uint16_t*) (d_w + gu_bytes), d_h, d_out, n_ff, n_embd, n_embd, 1, st);
                    ck(cudaMemcpyAsync(dev.data(), d_out, (size_t) n_embd * 4, cudaMemcpyDeviceToHost, st));
                    ck(cudaStreamSynchronize(st));
                    e_gpu = rel_error(dev.data(), want);
                    e_cc = rel_error(dev.data(), std::vector<double>(cpu.begin(), cpu.end()));
                    together = gu_bytes % 16 ? ", down NOT on a 16-byte boundary (the plain gemv)" : "";
                    ++bf16_checked;
                }
                if (card) {
                    ck(cudaMemcpy(d_w, gu, gu_bytes, cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(d_w + gu_bytes, down, d_bytes, cudaMemcpyHostToDevice));
                    poly::ink::SituGroups sg{};
                    sg.n = 1;
                    sg.start[1] = 1;
                    sg.scale[0] = no_scale ? 1.f : s;
                    kernels::native_mmvq((int) tgu->type, d_w, d_xq, d_gu, n_embd, 2 * n_ff, 1, st);
                    poly::ink::situ_rows(d_gu, d_h, n_ff, 1, sg, situ.beta, situ.linear_beta, st);
                    kernels::native_quantize_q8_1(d_h, d_hq, n_ff, 1, st);
                    kernels::native_mmvq((int) td->type, d_w + gu_bytes, d_hq, d_out, n_ff, n_embd, 1, st);
                    ck(cudaMemcpyAsync(dev.data(), d_out, (size_t) n_embd * 4, cudaMemcpyDeviceToHost, st));
                    ck(cudaStreamSynchronize(st));
                    e_gpu = rel_error(dev.data(), want);
                    e_cc = rel_error(dev.data(), std::vector<double>(cpu.begin(), cpu.end()));
                    ++card_checked;
                    // the engine's launch: two copies in one launch a stage, each its own group of one row
                    kernels::MmvqSlots sgu{}, sdn{};
                    for (int j = 0; j < 2; ++j) {
                        sgu.w[j] = d_w;
                        sgu.x[j] = d_xq;
                        sgu.y[j] = d_gu + (size_t) j * 2 * n_ff;
                        sdn.w[j] = d_w + gu_bytes;
                        sdn.x[j] = (const uint8_t*) d_hq + (size_t) j * hq_bytes;
                        sdn.y[j] = d_out + (size_t) j * n_embd;
                    }
                    together = ", two in a launch: no kernel";
                    if (kernels::native_mmvq_slots((int) tgu->type, sgu, 2, n_embd, 2 * n_ff, st)) {
                        poly::ink::SituGroups s2{};
                        s2.n = 2;
                        s2.start[1] = 1;
                        s2.start[2] = 2;
                        s2.scale[0] = s2.scale[1] = sg.scale[0];
                        poly::ink::situ_rows(d_gu, d_h, n_ff, 2, s2, situ.beta, situ.linear_beta, st);
                        kernels::native_quantize_q8_1(d_h, d_hq, n_ff, 2, st);
                        if (kernels::native_mmvq_slots((int) td->type, sdn, 2, n_ff, n_embd, st)) {
                            std::vector<float> two((size_t) 2 * n_embd);
                            ck(cudaMemcpyAsync(two.data(), d_out, two.size() * 4, cudaMemcpyDeviceToHost, st));
                            ck(cudaStreamSynchronize(st));
                            same = std::memcmp(two.data(), dev.data(), (size_t) n_embd * 4) == 0 &&
                                   std::memcmp(two.data() + n_embd, dev.data(), (size_t) n_embd * 4) == 0;
                            together = same ? ", two in a launch: the same bits" : ", two in a launch: OTHER BITS";
                        }
                    }
                }
                // the engine's moe_card() launches: the expert found through a table by its pick, twice (two rows),
                // SITU with the scale found by the pick (situ_rows_ids)
                double e_ids = -1;
                const char* byid = "";
                if (card) {
                    std::vector<const void*> table((size_t) n_expert, nullptr);
                    table[(size_t) e] = d_w;
                    const void** d_table = nullptr;
                    int32_t* d_ids = nullptr;
                    float* d_scale = nullptr;
                    ck(cudaMalloc(&d_table, table.size() * sizeof(void*)));
                    ck(cudaMalloc(&d_ids, 2 * sizeof(int32_t)));
                    ck(cudaMalloc(&d_scale, (size_t) n_expert * sizeof(float)));
                    const int32_t two_ids[2] = {e, e};
                    std::vector<float> sc((size_t) n_expert, no_scale ? 1.f : s);
                    ck(cudaMemcpy(d_table, table.data(), table.size() * sizeof(void*), cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(d_ids, two_ids, sizeof two_ids, cudaMemcpyHostToDevice));
                    ck(cudaMemcpy(d_scale, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice));
                    const kernels::MmvqIds gu_ids{d_table, d_ids, 0, d_xq, kernels::native_q8_1_bytes(n_embd), 2, d_gu, (size_t) 2 * n_ff};
                    const kernels::MmvqIds dn_ids{d_table, d_ids, gu_bytes, d_hq, hq_bytes, 1, d_out, (size_t) n_embd};
                    if (kernels::native_mmvq_ids((int) tgu->type, gu_ids, 2, n_embd, 2 * n_ff, st)) {
                        poly::ink::situ_rows_ids(d_gu, d_h, n_ff, 2, d_ids, d_scale, situ.beta, situ.linear_beta, st);
                        kernels::native_quantize_q8_1(d_h, d_hq, n_ff * 2, 1, st);
                        if (kernels::native_mmvq_ids((int) td->type, dn_ids, 2, n_ff, n_embd, st)) {
                            std::vector<float> two((size_t) 2 * n_embd);
                            ck(cudaMemcpyAsync(two.data(), d_out, two.size() * 4, cudaMemcpyDeviceToHost, st));
                            ck(cudaStreamSynchronize(st));
                            const std::vector<double> one(dev.begin(), dev.end());
                            e_ids = std::max(rel_error(two.data(), one), rel_error(two.data() + n_embd, one));
                        }
                    }
                    ck(cudaFree(d_table));
                    ck(cudaFree(d_ids));
                    ck(cudaFree(d_scale));
                    byid = e_ids < 0 ? ", by its pick: NO KERNEL" : e_ids == 0 ? ", by its pick: the same bits"
                           : e_ids < 1e-6 ? ", by its pick: within 1e-6" : ", by its pick: OTHER VALUES";
                }
                const bool pass = e_cpu < 0.05 && (!card || e_gpu < 0.05) && same && (!card || (e_ids >= 0 && e_ids < 1e-6)) &&
                                  (!bf16 || (e_gpu >= 0 && e_gpu < 0.05 && e_cc >= 0 && e_cc < 1e-3));
                ok = ok && pass;
                std::printf("blk.%d expert %3d  %s/%s  scale %.6g  relative error: CPU %.4f, GPU %s, GPU vs CPU %s%s%s%s\n",
                            il, e, tgu->type_name(), td->type_name(), s, e_cpu,
                            card || bf16 ? std::to_string(e_gpu).c_str() : "(stays on the CPU)",
                            card || bf16 ? std::to_string(e_cc).c_str() : "-", together, byid, pass ? "" : "  FAIL");
            }
            if (card || bf16) {   // cudaFree of nullptr is a no-op
                ck(cudaFree(d_x));
                ck(cudaFree(d_xr));
                ck(cudaFree(d_gu));
                ck(cudaFree(d_h));
                ck(cudaFree(d_out));
                ck(cudaFree(d_xq));
                ck(cudaFree(d_hq));
                ck(cudaFree(d_w));
            }
        }
        // a file with BF16 expert layers must have had them checked; one without (the Deck's Q3_K_XL) has nothing to check
        if (card_checked == 0 || (bf16_layers > 0 && bf16_checked == 0)) {
            std::printf("FAIL: no %s expert ran on the card (VALIDITY)\n", card_checked == 0 ? "quantized" : "BF16");
            return 1;
        }
        std::printf("%s (%d quantized and %d BF16 experts on the card; %d of the tested layers BF16)\n", ok ? "PASS" : "FAIL",
                    card_checked, bf16_checked, bf16_layers);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "poly_ink_expert_parity: %s\n", e.what());
        return 1;
    }
}
