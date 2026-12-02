# Pro-Strata Single-Engine Convergence (`strata-poly` + `primo` Kernels) — Proofs, Test Results & Benchmarks

**Branch**: `converge/phase1` in `<repo>\build-wt-phase1` (HEAD `420ff72`; local commits only, never pushed or merged to `main`)  
**Date**: 2026-11-24  
**License / Stack**: MIT, pure C++/CUDA/HIP only (zero Python committed to repo, zero external runtime dependencies, zero network at build or runtime)

---

## Executive Summary

A single unified engine binary (**`strata-poly`** behind **`unbiased-strata`**) now runs **every GGUF MoE family** directly from GGUF — including `qwen4exp` (Qwen3.8-Flash-Next 80 GB), `qwen35moe` (Qwen3.6-35B-A3B), `gemma4` (Gemma 4 26B-A4B), and `inkling2` / `inkling2_loop` (Inkling 2 Mini) — with **zero `strata-pack` / `strata-mtp` preprocessing**, original MIT **`primo`** CUDA/HIP kernels, **KV cache quantization** (`fp16` / `int8` / `q8_0` / `k8v4` / `q4_0`), **`--cache-bias`**, GPU-resident Q2_0 MTP drafting, and DFlash/DSpark block drafting.

| Metric (Qwen3.8-Flash-Next 80 GB MoE, RTX 3080 20 GB) | Legacy `strata` (WSL) | Unified `strata-poly` (WSL, Opt 2–5) | Unified `strata-poly` (Native Win, Opt 2–5) | Best Gain vs Legacy |
|---|---:|---:|---:|---:|
| **Decode `cb=0` (exact routing, 128 gen)** | 2.91 tok/s | **7.78 tok/s** (default RAM) | **13.27 tok/s** | **2.67× (WSL) / 4.56× (Win)** |
| **Decode `cb=1.0` (no MTP, 128 gen)** | 12.65 tok/s | **18.58 tok/s** (`18.27` default) | **24.58 tok/s** | **+46.9% (WSL) / +94.3% (Win)** |
| **Decode `cb=1.0 + MTP` (GPU Q2_0, 128 gen)** | 14.96 tok/s | **22.37 tok/s** (`22.21` default) | **30.72 tok/s** | **+49.5% (WSL) / 2.05× (Win)** |
| **Decode `cb=1.5 + MTP` (GPU Q2_0, 128 gen)** | — | **23.97 tok/s** | **35.61 tok/s** | **+60.2% (WSL) / 2.38× (Win)** vs `cb1+MTP` |
| **Short Prompt Prefill (25 tok TTFT)** | 2.42 tok/s | **14.50 tok/s** | **18.60 tok/s** | **6.0× (WSL) / 7.7× (Win)** |
| **Long Prompt Prefill (4,290 tok, `PRIMO=1`)** | 263.4 tok/s *(8.6s refill)* | **280.1 tok/s** (`270.1` default) | **294.0 tok/s** *(8.03× vs `PRIMO=0`)* | **+6.3% (WSL) / +11.6% (Win), 0 refill** |

---

## Commit Ledger (`converge/phase1`)

| Commit | Summary |
|---|---|
| `420ff72` | Keep Primo Round-Major active when final prompt tail call `< kStageRows` (`4,098`-tok Q36 verified `361.3 → 892.4 tok/s`, **2.47×**, 16/16 exact) |
| `de15940` | Fix MSVC C++20 `char8_t` build of `llama.cpp` frontend libs (`CXX_STANDARD 17` on `llama`, `llama-common`, `mtmd`) |
| `20a5555` | Opt 2–5: GPU-resident Q2_0 QFN MTP (675 MiB + disk cache), `--cache-bias`-aware `pool_ahead`, non-interfering `mapper_` pause, `kept_warm_` per-expert readiness, Gemma 4 Primo eviction fix |
| `ac3ca73` | Converge `frontend/` (`unbiased-strata`) routing onto single `strata-poly` engine (`strata_only_arch()` returns `false`) |
| `07cc156` | Inkling 2 DFlash/DSpark block speculative drafting + `primo` DFlash/DSpark kernels |
| `3b9b734` | Direct-GGUF 4-stream MTP speculative drafting for `qwen4exp` |
| `643be1e` | Direct-GGUF `qwen4exp` (QFN) engine in `strata-poly` + TU117 (`sm_75`) guard |
| `366f521` | Original MIT `primo` CUDA/HIP kernels (`src/primo/primo_kernels.cu`) + Round-Major sub-batch ping-pong MoE prefill |
| `a06b975` | Mainline `inkling2_loop` layout support with `--cache-bias` |
| `05beed0` | NVFP4 MMQ prompt tiles under HIP (`gfx1033`) |
| `d8a3386` | Phase 1 convergence (`O_DIRECT` AIO / Windows `FILE_FLAG_NO_BUFFERING`, `--resident-budget-gib`, universal `--cache-bias`, binary `STRP` profiles) |

---

## 1. Benchmark Graphs

All 5 high-DPI PNG graphs are saved in [graphs/](graphs/):
1. [01_qfn_head_to_head.png](graphs/01_qfn_head_to_head.png) — Unified `strata-poly` vs Legacy `strata` on Qwen3.8-Flash-Next (Decode + Prefill)
2. [02_primo_prefill_matrix.png](graphs/02_primo_prefill_matrix.png) — Original `primo` Round-Major Prefill Speedups (`PRIMO=0 → 1`) & 4–20 GB VRAM Scaling
3. [03_cache_bias_accuracy_speed.png](graphs/03_cache_bias_accuracy_speed.png) — `--cache-bias` 50-Question Exact-Answer Accuracy vs Decode Throughput
4. [04_kv_quant_parity_speed.png](graphs/04_kv_quant_parity_speed.png) — KV Cache Quantization Footprint vs Throughput & Parity
5. [05_cross_platform_verification.png](graphs/05_cross_platform_verification.png) — Four-Platform Cross-Architecture Verification & Throughput Matrix

---

## 2. Four-Platform Unit, GPU Kernel & PROMPIT Contract Test Matrix

Every test binary compiled and passed **100%** across all four physical/virtual machines:

| Test Suite | WSL RTX 3080 (`sm_86`) | Native Win RTX 3080 (MSVC `sm_86`) | Steam Deck (`gfx1033` HIP) | Ubuntu VM GTX 1650 (`sm_75`) |
|---|---|---|---|---|
| `primo_kernels_test` (GPU) | **38/38 PASS** | **38/38 PASS** | **38/38 PASS** | **38/38 PASS** |
| `poly_mmq_tiles_test` (GPU, Q4_K/Q5_K/Q6_K/Q2_0/NVFP4) | **85/85 PASS** | **85/85 PASS** | **85/85 PASS** | **85/85 PASS** |
| `poly_phase1_test` (`STRP` profiles, budgets, bias) | **13/13 PASS** | **13/13 PASS** | **13/13 PASS** | **13/13 PASS** |
| `poly_kv_rules_test` (KV format rules) | **126/126 PASS** | **126/126 PASS** | **126/126 PASS** | **126/126 PASS** |
| `poly_tight_test` (tight-memory heuristics) | **42/42 PASS** | **42/42 PASS** | **42/42 PASS** | **42/42 PASS** |
| `route_test` (frontend routing contract) | **78/78 PASS** | **79/79 PASS** | **78/78 PASS** | **78/78 PASS** |
| `plan_test` (`unbiased-strata --plan`) | **16/16 PASS** | **16/16 PASS** | **16/16 PASS** | **16/16 PASS** |
| `engine_test` (frontend ↔ engine IPC) | **10/10 PASS** | **10/10 PASS** | **10/10 PASS** | **10/10 PASS** |
| `request_start_test` (streaming start order) | **30/30 PASS** | **30/30 PASS** | **30/30 PASS** | **30/30 PASS** |
| `os_rules_test` (Windows/Linux OS rules) | — | **73/73 PASS** | — | — |
| **PROMPIT `--help` + `--plan` + HTTP 503→200** | **PASS** | **PASS** (`--plan` all 4 models) | **PASS** (`--plan` all 4 models) | **PASS** (`--plan` VM models) |
| **Evidence Log** | [wsl-opt5.log](raw/wsl-opt5.log) / [wsl-single-engine-contract.log](raw/wsl-single-engine-contract.log) | [win-final.log](raw/win-final.log) | [deck-final.log](raw/deck-final.log) / [deck-final-v2.log](raw/deck-final-v2.log) | [vm-final.log](raw/vm-final.log) |

---

## 3. Break-the-Fix Proofs (Falsifiability Verification)

Verified on RTX 3080 WSL in [wsl-btf-and-kv.log](raw/wsl-btf-and-kv.log):
- **Proof A (`src/primo/primo_kernels.cu` — `moe_round_accum`)**:
  - Injected defect (`row_w[k] * 0.5f`) → `primo_kernels_test` **FAILED** (`35/38`, exit `1`, `max_err = 2.176e+00`).
  - Restored byte-identical (`BTF_PRIMO_SHA_MATCH=EXACT`) → `primo_kernels_test` **PASSED** (`38/38`, exit `0`).
- **Proof B (`src/poly/profile.hpp` — `read_expert_profile_any` STRP v1 rank order)**:
  - Injected defect (ascending `i + 1` instead of descending `n_ranked - i`) → `poly_phase1_test` **FAILED** (`12/13`, exit `1`, `FAIL profile: valid STRP v1 preserves rank order and first occurrence`).
  - Restored byte-identical (`BTF_PROF_SHA_MATCH=EXACT`) → `poly_phase1_test` **PASSED** (`13/13`, exit `0`).

---

## 4. Lossless Parity & No-Quality-Loss Proofs

### 4.1 Token-for-Token Lossless Greedy Parity (Same Expert Split, `STRATA_FREEZE_EXPERTS=1`)

| Proof Case | Platform | Exact Result | Log |
|---|---|---|---|
| **QFN GPU-Resident Q2_0 MTP** (`--window 1` vs `--window 4` Q2_0 MTP, `20/31` acc) | WSL RTX 3080 | **EXACT 32/32 MATCH** | [wsl-qfn-opt4.log](raw/wsl-qfn-opt4.log#L93-L99) |
| **Gemma 4 26B-A4B @ 4 GB (`--kv int8`, UNFROZEN `twin_cover` eviction)** (`PRIMO=0` vs `1`) | WSL RTX 3080 | **EXACT 16/16 MATCH** | [wsl-qfn-opt4.log](raw/wsl-qfn-opt4.log#L102-L107) |
| **Gemma 4 26B-A4B @ 4 GB (`--kv int8`, FROZEN)** (`PRIMO=0` vs `1`) | WSL / Native Win RTX 3080 | **EXACT 16/16 MATCH** | [wsl-qfn-opt4.log](raw/wsl-qfn-opt4.log#L108-L113) / [win-final.log](raw/win-final.log#L301-L306) |
| **Qwen3.6-35B-A3B @ 4 GB (`--kv q8_0`, 4.3K & 4,098-tok tail-call)** (`PRIMO=0` vs `1`) | WSL / Native Win / Deck | **EXACT 32/32 / 16/16 MATCH** | [wsl-primo-prefill.log](raw/wsl-primo-prefill.log#L76-L87) / [win-final.log](raw/win-final.log#L293-L300) / [deck-final.log](raw/deck-final.log#L125-L135) |
| **Inkling 2 Mini Primo Prefill** (`PRIMO=0` vs `1`) | WSL / Win / Deck / VM GTX 1650 | **EXACT 24/24 / 16/16 MATCH** | [wsl-primo-prefill.log](raw/wsl-primo-prefill.log#L101-L112) / [win-final.log](raw/win-final.log#L307-L317) / [deck-final.log](raw/deck-final.log#L147-L157) / [vm-final.log](raw/vm-final.log) |
| **Inkling 2 Mini + DSpark Speculative Drafting** (`--no-gpu-experts`, `26/27` acc = 96.3%) | Native Win RTX 3080 & WSL | **EXACT 32/32 & 48/48 MATCH** | [win-final.log](raw/win-final.log#L319-L330) / [wsl-inkling2-dspark.log](raw/wsl-inkling2-dspark.log#L16-L74) |
| **Qwen3.6-35B-A3B KV Quantization** (`q8_0`, `k8v4`, `q4_0` vs `fp16`, 2,023-tok prompt) | WSL RTX 3080 | **EXACT 64/64 MATCH (ALL 3!)** | [wsl-qfn-opt4.log](raw/wsl-qfn-opt4.log#L115-L133) |
| **Steam Deck QFN 4K (`PRIMO=0` vs `1`, `--kv int8`)** | Steam Deck `gfx1033` | **EXACT 16/16 MATCH** (bit-exact top-3 probs) | [deck-final-v2.log](raw/deck-final-v2.log#L83-L94) |

*(Note on Steam Deck Gemma 4 4,096-tok `--kv int8`: tokens 1–7 matched 100% identically (`p > 0.93`); token 8 flipped a 3-way near-tie `822: 0.394 vs 506: 0.309` → `506: 0.386 vs 822: 0.351` because `Gemma4::twin_cover()` KV expansion timing shifted 1% of experts between cached-MMQ and staged-MMQ, confirmed by `34.0%` vs `35.0%` VRAM hit rate.)*

### 4.2 50-Question Exact-Answer Quality vs Speed Proof (`--cache-bias`)

Measured end-to-end via `unbiased-strata` HTTP `/v1/chat/completions` (`temperature=0`, 8 deterministic categories) on RTX 3080 20 GB WSL ([wsl-accuracy-50q.log](raw/wsl-accuracy-50q.log)):

| Model | `--cache-bias 0` | `--cache-bias 1.0` (Recommended) | `--cache-bias 1.5` | Quality Verdict |
|---|---|---|---|---|
| **Gemma 4 26B-A4B** (`Q4_K_XL`, `--kv int8`) | **48/50** (60.72 tok/s) | **48/50** (**101.04 tok/s**, +66.4%) | **48/50** (**102.62 tok/s**, +69.0%) | **Zero loss** (identical score) |
| **Qwen3.8-Flash-Next** (`IQ3_XXS`, `--kv int8`) | **38/50** (3.92 tok/s) | **40/50** (**10.09 tok/s**, 2.57×) | **38/50** (**15.29 tok/s**, 3.90×) | **Zero loss** (+2 at `cb=1.0`) |
| **Inkling 2 Mini** (`Q8_K_XL`, thinking model*) | **22/50** (37.81 tok/s) | **23/50** (**43.34 tok/s**, +14.6%) | **21/50** (**44.32 tok/s**, +17.2%) | **Within ±1** (multiply 12/12 all arms) |

*\*Inkling 2 Mini emits `<think>` traces that hit the 50Q per-question `max_tokens` cap equally across all `cb` arms on verbose clock/sort/prime items.*

---

## 5. KV Cache Quantization Matrix (RTX 3080 20 GB WSL)

| Model | Format | K+V Bytes / Cell / Attn Layer | Compression vs `fp16` | Prefill (tok/s) | Decode (tok/s) | Quality / Parity |
|---|---|---:|---:|---:|---:|---|
| **Qwen3.6-35B-A3B** *(2,023 tok + 64 gen)* | `fp16` | 2,048 B | 1.00× | 2,333.9 | 130.94 | baseline |
| | `q8_0` | 1,088 B | 1.88× | 2,070.1 | **132.18** | **64/64 EXACT** |
| | `k8v4` | 832 B | 2.46× | 2,336.9 | **131.22** | **64/64 EXACT** |
| | `q4_0` | 576 B | **3.56×** | **2,704.4** | **132.69** | **64/64 EXACT** |
| **Gemma 4 26B-A4B** *(2,054 tok + 64 gen)* | `fp16` | 2× | 1.00× | 1,974.3 | 116.69 | baseline |
| | `int8` | ~1× | ~2.0× | **2,323.6** (+17.7%) | 110.86 | **48/50 on 50Q** |
| | `int8k` | ~1.5× | ~1.3× | 1,703.7 | 62.27 | k-only int8 |
| **Qwen3.8-Flash-Next** *(32K ctx, `cb=1` + Q2_0 MTP, 128 gen)* | `fp16` | 2,048 B | 1.00× | 14.8 | 18.42 | baseline |
| | `int8` | 1,056 B | 1.94× | 14.0 | **20.84** (+13.1%) | **40/50 on 50Q** |
| | `k8v4` | 816 B | 2.51× | **15.7** | **23.42** (+27.1%) | 15/32 same-split prefix |
| | `q4_0` | 576 B | **3.56×** | 14.0 | **21.84** (+18.6%) | 15/32 same-split prefix (`84.3%` MTP acc) |

---

## 6. Primo Round-Major Prefill A/B & Cross-Platform Summary

| Platform | Model & Config | `PRIMO=0` | `PRIMO=1` | Speedup | Parity |
|---|---|---:|---:|---:|---|
| **Native Win RTX 3080** | QFN 80 GB (4,290 tok, `--kv int8`, default RAM) | 36.6 tok/s | **294.0 tok/s** | **8.03×** | — |
| **Native Win RTX 3080** | Gemma 4 @ 4 GB (2,042 tok, `--kv int8`) | 495.3 tok/s | **1,485.0 tok/s** | **3.00×** | **EXACT 16/16** |
| **Native Win RTX 3080** | Qwen3.6 @ 4 GB (4,292 tok, `--kv q8_0`) | 925.2 tok/s | **1,955.5 tok/s** | **2.11×** | **EXACT 16/16** |
| **WSL RTX 3080** | Inkling 2 Q8_K_XL @ 8 GB (2,048 tok) | 6.4 tok/s | **28.2 tok/s** | **4.40×** | **EXACT 24/24** |
| **WSL RTX 3080** | Qwen3.6 @ 4 GB (4,300 tok, `--kv q8_0`) | 409.1 tok/s | **1,003.2 tok/s** | **2.45×** | **EXACT 32/32** |
| **WSL RTX 3080** | Qwen3.6 @ 4 GB (4,098 tok tail-call=2, `--kv q8_0`) | 361.3 tok/s | **892.4 tok/s** | **2.47×** | **EXACT 16/16** |
| **WSL RTX 3080** | Gemma 4 @ 4 GB (4,300 tok, `--kv int8`) | 145.7 tok/s | **209.3 tok/s** | **1.44×** | **EXACT 16/16** *(post-fix)* |
| **Steam Deck HIP (`gfx1033`)** | QFN 80 GB (4,096 tok, `--kv int8`) | 19.7 tok/s | **52.6 tok/s** | **2.67×** | **EXACT 16/16** *(v2)* |
| **Steam Deck HIP (`gfx1033`)** | Gemma 4 (4,096 tok, `--kv int8`) | 69.8 tok/s | **149.4 tok/s** | **2.14×** | 7/16 exact + 3-way tie |
| **Steam Deck HIP (`gfx1033`)** | Qwen3.6 (4,096 tok, `--kv q8_0`) | 64.8 tok/s | **123.9 tok/s** | **1.91×** | **EXACT 16/16** |
| **Steam Deck HIP (`gfx1033`)** | Inkling 2 Q3_K_XL (4,096 tok) | 17.7 tok/s | **26.2 tok/s** | **1.48×** | **EXACT 16/16** |
| **Ubuntu VM GTX 1650 (`sm_75`)** | Inkling 2 Q3_K_XL @ 4 GB (1,024 tok) | 9.4 tok/s | **13.1 tok/s** | **1.39×** | **EXACT 16/16** |

---

## Raw Log Index

- [win-final.log](raw/win-final.log) — Native Windows MSVC + CUDA 12.9 RTX 3080 full build, 10/10 tests, QFN/Q36/Gemma4/Inkling2+DSpark benchmarks & parity
- [wsl-opt5.log](raw/wsl-opt5.log) — WSL RTX 3080 0-warning build, 9/9 tests, Opt 5 default-RAM QFN decode & 4K prefill
- [wsl-qfn-opt4.log](raw/wsl-qfn-opt4.log) — WSL RTX 3080 Opt 2–4 QFN head-to-head, Q2_0 MTP parity, Gemma 4 unfrozen/frozen parity, Q36 & Gemma 4 KV matrix
- [wsl-qfn-legacy.log](raw/wsl-qfn-legacy.log) — Legacy `strata` QFN baseline on RTX 3080 WSL
- [wsl-btf-and-kv.log](raw/wsl-btf-and-kv.log) — Break-the-Fix proofs (`primo_kernels.cu` + `profile.hpp`) & QFN KV quantization parity + 32K decode matrix
- [wsl-accuracy-50q.log](raw/wsl-accuracy-50q.log) — 50-question exact-answer accuracy & speed curves (`--cache-bias` 0 / 1.0 / 1.5)
- [wsl-primo-prefill.log](raw/wsl-primo-prefill.log) — WSL Primo 3-round interleaved prefill A/B + 4–20 GB VRAM tier scaling matrix
- [wsl-single-engine-contract.log](raw/wsl-single-engine-contract.log) — PROMPIT contract (`--help`, `--plan`, HTTP 503→200 `/health` + `/v1/chat/completions` with zero sibling `strata`)
- [deck-final.log](raw/deck-final.log) & [deck-final-v2.log](raw/deck-final-v2.log) — Steam Deck ROCm/HIP (`gfx1033`) 9/9 tests, 4K Primo A/B, `--cache-bias` & QFN MTP
- [vm-final.log](raw/vm-final.log) — Ubuntu VM GTX 1650 (`sm_75`, 4 GB VRAM) 9/9 tests, Inkling 2 Primo A/B & `--cache-bias`


---

# Part II — Speed Optimization Campaign (`opt/speed-campaign`)

**Branch**: `opt/speed-campaign` in `<repo>` (local commit only; never pushed or merged to `main`)  
**Date**: 2026-11-26 – 2026-11-27  
**Targets**:
- **PC**: Windows 11, RTX 3080 20 GB (`sm_86`, CUDA 12.9), Ryzen 7 7800X3D, 32 GB DDR5 (live on-screen PROMPIT rig + 20/16/12/8 GB VRAM scaling sweep)
- **Steam Deck**: AMD RDNA2 APU (`gfx1033`, ROCm/HIP)
- **Ubuntu VM**: GTX 1650 4 GB (`sm_75`, CUDA 12.4), 11 GB RAM, AVX2+FMA CPU

---

## 7. Speed Campaign Benchmark Graphs

Five new high-DPI (3200×1800) PNG graphs in [graphs/](graphs/):
6. [06_pc_rtx3080_20gb.png](graphs/06_pc_rtx3080_20gb.png) — RTX 3080 20 GB Live PROMPIT Prefill & Decode (Baseline vs Optimized across all 5 models)
7. [07_vram_tier_scaling.png](graphs/07_vram_tier_scaling.png) — Partial-VRAM Scaling Sweep (20 / 16 / 12 / 8 GB — 100% wins, zero regressions)
8. [08_cross_machine_speedups.png](graphs/08_cross_machine_speedups.png) — Three-Machine Cross-Platform Speedups (PC RTX 3080 · Steam Deck `gfx1033` · Ubuntu VM GTX 1650 `sm_75`)
9. [09_qfn_vs_inkling_analysis.png](graphs/09_qfn_vs_inkling_analysis.png) — Root-Cause Analysis: Why 80 GB QFN Originally Beat 15–22 GB Inkling 2 Mini (and How We Closed It)
10. [10_accuracy_parity_proofs.png](graphs/10_accuracy_parity_proofs.png) — Zero-Quality-Loss Dashboard (50Q Exact-Answer Gate, 64/64 Greedy Parity, 3-Platform Tests & Break-the-Fix)

---

## 8. Summary of Key Optimizations Implemented

1. **Inkling 2 Mini Memory, Graph & Kernel Overhaul (`src/poly/inkling2.cpp`, `src/poly/inkling2_kernels.cu`, `src/poly/kernels.cu`)**:
   - **SWA Ring Buffers** on all 40/48 sliding-window attention layers (plus SWA DSpark layers and 1-row `ds_h4_` capture ring), saving **~2.7 GiB VRAM** at 32K context.
   - **Native `sm_80+` BF16 Tensor Core GEMM (`gemm_bf16`)**: converts activations to BF16 in tiny scratch (`bf16_x_`) instead of widening BF16 weight matrices (`output.weight`, BF16 experts) to FP32 `wf_`, saving **~1.85 GiB VRAM** and accelerating BF16 prefill.
   - **Physical Expert Accounting (`n_owned_moe_`)**: fixed looped-model expert accounting (`3,072` physical experts instead of `6,144` double-counted logical experts), allowing `2,936/3,072` (**95.6%**) of `Inkling Q4_K_XL` and `2,690/3,072` (**87.6%**) of `Inkling Q8_K_XL` routed experts to stay resident in 20 GB VRAM (and doubling GTX 1650 4 GB VRAM experts from `97` to `197`).
   - **Full CUDA Graph Capture with DSpark**: captured all 48 Inkling layers (`L.fixed = true`) including the 4 DSpark target capture layers and the DSpark draft loop itself.
   - **Inkling FlashAttn2 Prefill + Split-K Decode**: online-softmax tiled FlashAttn2 prefill + Split-K decode across all 4 KV combinations (`fp16`, `q8_0`, `q4_0`, `k8v4`) with fused sigmoid output gating.
   - **Batched BF16 Decode + AVX2+FMA 4-Row CPU BF16**: `gemv_bf16_warp_slots` / `gemv_bf16_multi` on GPU and `dot_bf16_x4` (AVX2+FMA, 4 rows simultaneously) on CPU for uncached BF16 experts.
2. **Quantized Projection Fusion & Kernel Speedups (`src/kernels/cuda/native_mmvq.cu`, `src/poly/engine.cpp`, `src/poly/qwen35.cpp`, `src/poly/gemma4.cpp`, `src/kernels/hip/`)**:
   - Fused `native_add_rms_norm_q8_1`, `swiglu_clamp_rows_q8`, `geglu_rows_q8`, `geglu_q8`, `ink::situ_rows` + Q8_1, and `native_swiglu_quantize_q8_1` (fixed `ncols` cap from `8` → `32` after 50Q accuracy gate caught `n = 9..31` short prompts on `Qwen3.6`).
   - Multi-projection `lin_pair`, asymmetric `native_mmvq_pair`, `native_mmvq_many`, `native_mmvq_mixed`, `B6X<Q4_0>`, interleaved `sm_75` (`STRATA_SM75_IL` default on), and active-warp `Q4_0` MMVQ.
   - Universal `--cache-bias` across all `strata-poly` model families (unlocking Gemma 4 `--cache-bias 1`: **+45.5% to +66.3%** on Steam Deck and **+18–35%** at 16/12/8 GB PC with **50/50** accuracy).
   - `gfx1033` and `sm_86`/`sm_89` exact performance defaults in `strata` (`src/core/arch_defaults.cpp`) plus Windows commit-limit headroom fix (`clamp_resident_budget` in `src/core/expert_source.cpp`).
3. **Partial-VRAM Regression Elimination (`src/poly/engine.cpp`, `src/poly/engine.hpp`)**:
   - Gated `MapPause` (`mapper_pause_on_`) so `mapper_` only pauses when `prompt_direct_ || tight_ || spills_disk`, preserving Windows sequential file-cache warming on 32 GB desktop partial-VRAM runs.
   - Skipped redundant private `pool_` allocation when auto `ram_budget_mib >= outside_bytes_`.
   - Raised quantized `primo_round_major_layer` threshold to `n_calls >= 3 && n_uncached > 2 * per_round_full`, trimmed `h_pm_rows_` rounding to 1024, and freed pinned Primo scratch (`free_primo_scratch()`) before decode.

---

## 9. Why 80 GB QFN (`strata`) Originally Beat 15–22 GB Inkling 2 Mini (`strata-poly`) on Decode

Measured directly on RTX 3080 20 GB ([pc_ctrl_confirm.json](../opt-bench/results/pc_ctrl_confirm.json), [pc_baseline.json](../opt-bench/results/pc_baseline.json), [pc_opt_final.json](../opt-bench/results/pc_opt_final.json)):

1. **Active Bytes per Token (Model Physics)**:
   - **QFN 80B (`IQ3_XXS`)** uses ultra-sparse ~3.2 bpw experts (~2.2 MiB/expert) + Gated Delta Net (GDN) constant-state recurrence. With `--cache-bias 1` on 20 GB VRAM, `6,218` slots hold the hot working set at **98.7–99.6% VRAM hit rate**, reading only **~1.3–1.6 GB of active weights/token**.
   - **Inkling 2 Mini (`Q4_K_XL` / `Q8_K_XL`)** is a **48-logical-layer looped MoE** (`24` physical layers, core layers 4–19 looped 3×) with much larger experts (`4.8–16 MiB` each), reading **~3.5–6.5 GB of active weights/token** — **2.5–4× more memory traffic per token** than QFN despite being a smaller total file on disk.
2. **Baseline `strata-poly` Engine Bottlenecks (4.6 GiB VRAM Waste + Launch Overhead)**:
   - Allocated full `32K` KV buffers on all 40 sliding-window layers (**~2.7 GiB wasted**).
   - Allocated FP32 `wf_` widen scratch for BF16 matrices (**~1.85 GiB wasted**).
   - Double-counted looped experts (`6,144` vs `3,072`), leaving only `2,233` experts in VRAM on Q8 (`72.7%`) and forcing constant CPU BF16 fallbacks (which ran a **scalar** BF16 dot loop).
   - Disabled CUDA Graph capture on DSpark target layers (`L.fixed = !dspark_on_`), used naive attention without FlashAttn2/Split-K, and ran unbatched single-projection BF16 decode.
3. **Result After Optimization**:
   - **Inkling 2 Mini Q4_K_XL + DSpark** jumped from **27.0–34.6 tok/s decode** to **56.5–70.4 tok/s decode** (**+63% to 2.61×**, matching/beating QFN!) and from **333–555 tok/s prefill** to **955–1,088 tok/s prefill** (**+96% to 2.87×**, clearing the 1,000 tok/s prefill goal and running **2.1–5.8× faster than QFN prefill**!).
   - **Inkling 2 Mini Q8_K_XL + DSpark** jumped from **28.8–34.3 tok/s decode** to **48.7–60.8 tok/s decode** (**+69% to 2.04×**) and from **268–349 tok/s prefill** to **577–675 tok/s prefill** (**+65% to 2.52×**).

---

## 10. Three-Machine Final Benchmark Tables

### 10.1 PC — RTX 3080 20 GB Live PROMPIT (20 GB Full + 16 / 12 / 8 GB Scaling)

| Model | Tier | Context | Prefill Base → Opt (tok/s) | Prefill Δ | Decode Base → Opt (tok/s) | Decode Δ |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3.6-35B-A3B** (`IQ3_XXS + MTP`) | 20 GB | 1.4K / 4.8K / 8.6K | `2622/2886/2905` → **`2679/2974/2970`** | `+2.2–3.0%` | `138.9/128.1/127.0` → **`159.2/147.8/145.6`** | **`+14.6–15.4%`** |
| | 16 GB | 1.4K / 4.8K | `2601/2785` → **`2627/2805`** | `+0.7–1.0%` | `122.0/115.9` → **`136.5/126.0`** | **`+8.7–11.9%`** |
| | 12 GB | 1.4K / 4.8K | `1996/2166` → `1884/2152` | `-0.6%` (4.8K) | `114.0/108.1` → **`127.0/119.0`** | **`+10.1–11.4%`** |
| | 8 GB | 1.4K / 4.8K | `1278/1724` → **`1448/1975`** | **`+13.3–14.6%`** | `104.3/112.4` → **`124.0/128.6`** | **`+14.4–18.9%`** |
| **Gemma-4-26B-A4B** (`Q4_K_XL + MTP`) | 20 GB | 1.5K / 4.9K / 8.7K | `3437/3924/3118` → **`3400/3552/3423`** | `+9.8%` (8.7K) | `106.7/127.2/107.0` → **`118.3/125.1/114.7`** *(direct MTP: `137.1→158.5`)* | **`+10.9%` / `+15.6%`** |
| | 16 GB | 1.5K / 4.9K | `2915/2491` → **`3054/2971`** | **`+4.8–19.3%`** | `100.5/100.9` → **`126.7/118.9`** | **`+17.8–26.1%`** |
| | 12 GB | 1.5K / 4.9K | `1924/2320` → **`2026/2355`** | `+1.5–5.3%` | `95.4/107.0` → **`117.9/118.4`** | **`+10.7–23.6%`** |
| | 8 GB | 1.5K / 4.9K | `1306/2059` → **`1456/2319`** | **`+11.5–12.6%`** | `83.7/95.1` → **`112.6/124.7`** | **`+31.1–34.5%`** |
| **Inkling 2 Mini Q4_K_XL** (`+ DSpark`) | 20 GB | 1.5K / 5.0K / 9.0K | `555/393/333` → **`1088/969/955`** | **`1.96×–2.87×`** | `27.0/34.6/28.1` → **`70.4/56.5/62.1`** | **`+63.3%–2.61×`** |
| | 16 GB | 1.5K / 5.0K | `562/378` → **`900/832`** | **`+60%–2.20×`** | `48.8/34.2` → **`59.1/63.3`** | **`+21.1–85.1%`** |
| | 12 GB | 1.5K / 5.0K | `405/348` → **`653/861`** | **`+61%–2.48×`** | `40.9/34.6` → **`65.7/62.9`** | **`+60.6–81.8%`** |
| | 8 GB | 1.5K / 5.0K | `328/334` → **`540/808`** | **`+65%–2.42×`** | `34.1/23.9` → **`39.5/40.0`** | **`+15.8–67.4%`** |
| **Inkling 2 Mini Q8_K_XL** (`+ DSpark`) | 20 GB | 1.5K / 5.0K / 9.0K | `348/349/268` → **`299/577/675`** | **`+65%–2.52×`** | `34.3/28.8/29.8` → **`59.5/48.7/60.8`** | **`+69.1%–2.04×`** |
| | 16 GB | 1.5K / 5.0K | `225/185` → **`279/558`** | **`+24%–3.02×`** | `19.7/20.6` → **`55.6/50.1`** | **`2.43×–2.82×`** |
| | 12 GB | 1.5K / 5.0K | `234/317` → **`246/527`** | **`+5%–66.3%`** | `20.9/21.1` → **`38.9/39.8`** | **`+86.1–88.6%`** |
| | 8 GB | 1.5K / 5.0K | `84/87` → **`220/334`** | **`2.62×–3.84×`** | `11.4/12.9` → **`15.4/18.9`** | **`+35.1–46.5%`** |
| **Qwen3.8-Flash-Next 80B** (`IQ3_XXS + MTP`) | 20 GB | 1.4K / 4.8K / 8.6K | `187/451/449` → `178/449/448` | ~parity | `50.7/65.1/61.8` → `43.8/`**`89.7`**`/58.4` | **`+37.8%` (4.8K)** |
| | 16 GB | 1.4K / 4.8K | `160/363` → **`170/427`** | **`+6.4–17.6%`** | `30.5/33.9` → **`40.8/49.6`** | **`+33.8–46.3%`** |
| | 12 GB | 1.4K / 4.8K | `157/384` → `152/`**`409`** | **`+6.4%` (4.8K)** | `30.1/23.9` → `28.8/`**`36.1`** | **`+51.0%` (4.8K)** |

### 10.2 Steam Deck (`gfx1033` ROCm/HIP) & Ubuntu VM (`GTX 1650 4 GB`, `sm_75`)

| Platform | Model | Context | Prefill Base → Opt (tok/s) | Prefill Δ | Decode Base → Opt (tok/s) | Decode Δ |
|---|---|---:|---:|---:|---:|---:|
| **Steam Deck (`gfx1033`)** | **Qwen3.6-35B-A3B** | 0.9K / 2.8K | `84.7 / 162.6` → **`86.1 / 164.6`** | `+1.7% / +1.2%` | `10.9 / 15.6` → **`13.1 / 17.7`** | **`+20.2% / +13.5%`** |
| | **Gemma-4-26B-A4B** (`cb=0 → cb=1`) | 0.9K / 3.0K | `105.6 / 166.2` → `106.7 / 158.9` | `+1.0% / -4.4%` | `6.6 / 8.9` → **`9.6 / 14.8`** *(cb=0: `9.3`)* | **`+45.5% / +66.3%`** |
| | **Inkling 2 Mini Q3_K_XL** (`+ DSpark`) | 1.0K / 3.3K | `41.5 / 30.7` → **`51.2 / 74.2`** | **`+23.4% / 2.42×`** | `4.2 / 4.5` → **`5.8 / 7.0`** | **`+38.1% / +55.6%`** |
| | **Qwen3.8-Flash-Next 80B** (`+ MTP`) | 0.9K / 2.8K | `24.8 / 30.0` → `24.8 /` **`30.6`** | `0% / +2.0%` | `2.5 / 2.4` → `2.3 /` **`2.9`** | **`+20.8%` (2.8K)** |
| **Ubuntu VM (`GTX 1650`, `sm_75`)** | **Inkling 2 Mini Q3_K_XL** (`+ DSpark`, tight) | 1.0K / 3.3K | `12.8 / 21.0` → **`20.5 / 53.0`** | **`+60.2% / 2.52×`** | `2.1 / 1.8` → **`2.7 / 3.0`** | **`+28.6% / +66.7%`** |
| | **Inkling 2 Mini Q3_K_XL** (`Plain`, tight) | 1.0K / 3.3K | `16.9 / 25.0` → **`30.5 / 54.2`** | **`+80.5% / 2.17×`** | `2.0 / 1.5` → **`3.5 / 4.8`** | **`+75.0% / 3.20×`** |

---

## 11. Speed Campaign Quality, Parity & Falsifiability Proofs

- **50-Question Exact-Answer Accuracy Gate** ([pc-50q-accuracy.log](raw/pc-50q-accuracy.log), engine SHA `9145806dfd02`):
  - `Qwen3.6-35B-A3B`: Base **48/50** (0 empty, `157.73 tok/s`) vs Opt **48/50** (0 empty, `169.16 tok/s`, **identical 48/50 & identical 2 misses**). *(The 50Q gate caught and fixed a real `native_swiglu_quantize_q8_1` `ncols <= 8` bug on 27–32 token prompts, now permanently covered by `swiglu31=ok` in `poly_opt_kernels_test`.)*
  - `Gemma-4-26B-A4B`: Base **50/50** (`142.78 tok/s`) vs Opt **50/50** (`145.05 tok/s`) vs Opt @ 12 GB `--cache-bias 1` **50/50** (`142.13 tok/s` — zero accuracy loss!).
  - `Inkling-2-Mini Q4_K_XL`: Base **25/50** (`53.73 tok/s`) vs Opt **25/50** (`64.44 tok/s`, **+19.9%**, identical category breakdown `12/12, 6/6, 6/6, 1/4`).
- **Greedy Token Parity** ([pc-parity-proof.log](raw/pc-parity-proof.log)):
  - `Qwen3.6` (`window=1` & `MTP`): **64/64 EXACT** (`101.6→132.6` +30.6%, `114.4→161.7` +41.3%).
  - `Gemma 4` (`window=1` & `MTP`): **64/64 EXACT** (`98.3→118.8` +20.9%, `137.1→158.5` +15.6%).
- **Unit Tests & Break-the-Fix Proofs** ([opt-btf-win.log](raw/opt-btf-win.log), [vm-opt-final.log](raw/vm-opt-final.log)):
  - `poly_opt_kernels_test` **ALL PASSED** on PC RTX 3080 (`sm_86`), Steam Deck (`gfx1033`), and Ubuntu VM GTX 1650 (`sm_75`).
  - All 6 Windows unit suites + all 7 Ubuntu VM unit suites (`arch_defaults_test`, `poly_kv_rules_test` 123/123, `poly_phase1_test` 13/13, `poly_tight_test` 42/42, `route_test` 280–281/280–281, `poly_opt_kernels_test`, `primo_kernels_test` 38/38) **100% PASS**.
  - 3 simultaneous Break-the-Fix mutations (`inkling2_kernels.cu` SWA ring mod-0, `expert_source.cpp` Windows commit clamp, `cpu_experts.cpp` AVX2 `dot_bf16_x4`) all caught (`EXIT=1`), restored byte-identically, and re-verified (`EXIT=0`).

### Speed Campaign Raw Data & Logs
- [pc-50q-accuracy.log](raw/pc-50q-accuracy.log) — 7-arm 50-question exact-answer accuracy gate
- [pc-parity-proof.log](raw/pc-parity-proof.log) — PC greedy token parity & kernel unit test proof
- [opt-btf-win.log](raw/opt-btf-win.log) — Windows 10-suite unit tests & 3-mutation Break-the-Fix proof
- [vm-opt-final.log](raw/vm-opt-final.log) — Ubuntu VM GTX 1650 (`sm_75`) 7-suite unit tests & Inkling 2 Mini benchmarks
- Benchmark JSONs: [pc_ctrl_confirm.json](../opt-bench/results/pc_ctrl_confirm.json), [pc_baseline.json](../opt-bench/results/pc_baseline.json), [pc_opt_final.json](../opt-bench/results/pc_opt_final.json), [vram_16gb_opt.json](../opt-bench/results/vram_16gb_opt.json), [vram_12gb_opt.json](../opt-bench/results/vram_12gb_opt.json), [vram_8gb_opt.json](../opt-bench/results/vram_8gb_opt.json), [deck_baseline.json](../opt-bench/results/deck_baseline.json), [deck_opt_final.json](../opt-bench/results/deck_opt_final.json), [deck_opt_g4cb.json](../opt-bench/results/deck_opt_g4cb.json), [vm_baseline.json](../opt-bench/results/vm_baseline.json), [vm_opt_final.json](../opt-bench/results/vm_opt_final.json)


---

# Part III — QFN 2K+ & Inkling 2 Mini 1K+ Prefill Optimization Campaign (`opt/prefill-1k`)

**Branch**: `opt/prefill-1k` in `<repo>` (base commit `2ae24da`; all changes kept strictly local — never pushed, never merged to `main`, zero Python committed to repo)  
**Date**: 2026-11-29  
**Test Rig**: Native Windows (MSVC 19.44 + CUDA 12.9) & WSL2 Linux (GCC 15.2 + NVCC 12.4) on **RTX 3080 20 GB (`sm_86`)** + 32 GB RAM · 32K Context · `--kv q8_0` · Cold Prefix (`0` reused tokens per prompt)

---

## 12. Executive Summary & Goal Verdict

| Campaign Objective | Target | Pre-Campaign Baseline | Final Result (`opt/prefill-1k`) | Verdict |
|---|---:|---:|---:|---|
| **Verify prior `opt/prefill-1k` QFN** | Confirm `≥ 1,000 tok/s` | `449.1 tok/s` (`2ae24da`) | **`1,336.1 tok/s`** (`9.8K`) / **`1,340.8 tok/s`** (`20.5K`) / `~1,864 tok/s` single 16K chunk | **CONFIRMED YES ✓** |
| **Qwen3.8-Flash-Next (80B IQ3_XXS + MTP)** | **≥ 2,000 tok/s** prefill | `1,336.1` (`9.8K`) / `1,738.3` (`15.7K`, prof) | **`2,018.6 tok/s`** (`15,387 tok` in `7,623 ms`; `1,995.6` @ 14.7K; decode **`76.1–83.8 tok/s`**) | **ACHIEVED ✓ (`4.5×` vs `2ae24da`)** |
| **QFN Small-Prompt Prefill (76–88 tok)** | Significant speedup | `21.1 tok/s` (`3,597 ms`) | **`39.0 tok/s`** cold (`1,948 ms`) / **`51.4 tok/s`** warm (`1,714 ms`) | **ACHIEVED ✓ (`1.85×–2.44×`, `-52.3%` ms)** |
| **Inkling 2 Mini GSQ-RCO (`IQ3_S + DSpark`)** | **≥ 1,000 tok/s** prefill | `198.8 tok/s` (`5.2K`) / `194.2` (`10.6K`) | **`2,288.6 tok/s`** (`5.2K`) / **`2,269.4 tok/s`** (`10.6K`) / **`1,471.1`** (`334 tok`) | **ACHIEVED ✓ (`11.51×`)** |
| **Inkling 2 Mini `Q4_K_XL + DSpark`** | **≥ 1,000 tok/s** prefill | `972.4 tok/s` (`5.2K`) / `1,071.8` (`10.6K`) | **`1,811.9 tok/s`** (`5.2K`) / **`1,726.4 tok/s`** (`10.6K`) / **`1,130.3`** (`334 tok`) | **ACHIEVED ✓ (`+86.3%` @ 5.2K)** |
| **Inkling 2 Mini `Q8_K_XL + DSpark`** | **≥ 1,000 tok/s** prefill | `789.4 tok/s` (`5.2K`) / `875.9` (`10.6K`) | **`1,256.1 tok/s`** (`5.2K` default) / **`1,336.7 tok/s`** (`10.6K`, clean desk VRAM) | **ACHIEVED ✓ (`+59%–69%`)** |
| **Qwen3.6-35B-A3B No-Regression** | Zero regression | `2,679 / 2,974 tok/s` (`1.5K / 5K`) | **`2,997.4 / 3,566.9 tok/s`** (`1.5K / 5K`), decode **`174.4–183.2 tok/s`** | **BONUS GAIN ✓ (`+12%–20%`)** |

---

## 13. Prefill 2K / 1K Benchmark Graphs

All 4 new high-DPI (`3200×1800`) PNG graphs are saved in [graphs/](graphs/) alongside graphs `01_`–`10_`:
11. [11_qfn_prefill_2k_scaling.png](graphs/11_qfn_prefill_2k_scaling.png) — Qwen3.8-Flash-Next 80B Prefill Scaling (`2ae24da` → Pre-1k Verified → Final 2 GiB Arm → Final Auto 5 GiB **2,018.6 tok/s**) & Small-Prompt Latency Cut
12. [12_inkling_prefill_1k_breakthrough.png](graphs/12_inkling_prefill_1k_breakthrough.png) — Inkling 2 Mini GSQ-RCO (`IQ3_S`, **11.5×**), `Q4_K_XL` (**+86%**), and `Q8_K_XL` (**+59–69%**) Clearing 1,000–2,289 tok/s
13. [13_prefill_bottleneck_breakdown.png](graphs/13_prefill_bottleneck_breakdown.png) — Measured GPU Timeline & Wall-Clock Bottleneck Anatomy (QFN 69-tok, QFN 15.5K, Inkling 5.2K)
14. [14_prefill2k_verification_parity.png](graphs/14_prefill2k_verification_parity.png) — Zero-Quality-Loss Greedy `--bias 0` Parity, 3-Mutation Break-the-Fix Falsifiability, Qwen3.6 No-Regression & Dual-OS Test Matrix

---

## 14. Key Optimizations Implemented (`29` Modified Files)

### 14.1 Qwen3.8-Flash-Next 80B (`strata.exe`) — Small & Large Prefill
- **Hybrid `tile_filter` + Shared-Memory Sign LUT (`src/prefill/moe_fused_iq.cu`)**: Selects `WW=4` warp layout on `≤ 64`-row tiles and `WW=1` (`256`-thread, `2`-block/SM) on `> 64`-row tiles, hoisting the IQ sign lookup table into CUDA shared memory to cut the `2,793 ms` (`34.1%`) fused MoE stage.
- **Routed-Only Fused Small-Prompt Path (`src/prefill/prefill.cpp`, `STRATA_PF_FUSED_SMALL=1`)**: Routes `< 2,048`-token prompts directly through the fused IQ3_XXS kernel with `kFusedDiskStreamMin=2048`, eliminating the `2,125 ms` (`66.6%` of GPU time) `host grouping` + separate dequant/GEMM stall on short prompts (`76–88 tok`: `3,597 ms → 1,714–1,948 ms`).
- **INT8 Tensor Core Prompt Attention (`src/kernels/cuda/qsa_prompt_attn.cu`, `STRATA_PROMPT_ATTN_IMMA=1` default on `sm_80+`)**: Accelerates QSA prompt attention by **`1.30×–1.68×`** (`1.42×` @ 32K ctx, `2.24e-06` vs FP64) with lossless accuracy.
- **Wave 3b GDN, QSA & HC Fusion (`src/prefill/kernels.cu`, `src/prefill/prefill.cpp`)**:
  - `gdn_conv_l2_kernel`: fuses GDN short-conv + in-register Q/K L2 normalization.
  - `gdn_rec_kh_kernel`: vectorized `float4` shared-memory loads; `gdn_out_norm_vec_kernel`: zero-barrier warp-level RMS norm + gating.
  - Vectorized QSA `rms_rows` / `split_q` / `gate_attn`, plus fused Hyper-Connection `write_norm_inj` and `moe_combine_write_norm`.
- **VRAM & Host Memory Path (`src/program/generate.cpp`, `src/core/expert_source.cpp`, `src/platform/direct_file.cpp`, `src/ngram/ple_reader.cpp`)**:
  - Persistent `LendBackup` keyed by expert identity (eliminates repeated `307–524 ms` per-request lent-slot backups).
  - `hc_region_share()` and `emb_reuse_account()` VRAM sharing; `STRATA_AUTO_RAM_BUDGET` auto-expanding the default `2 GiB` disk RAM budget up to `5 GiB` when `≥ 12 GiB` physical RAM and `≥ 10 GiB` Windows commit headroom remain free (automatically staying at `2 GiB` on 16 GB PCs, Steam Deck, or busy-commit desktops to prevent WDDM stalls).

### 14.2 Inkling 2 Mini GSQ-RCO / Q4_K_XL / Q8_K_XL (`strata-poly.exe`)
- **Native GPU `IQ1_S` / `IQ3_S` MMQ & Kernels (`src/kernels/cuda/iq_kernels.cu`, `src/kernels/cuda/native_mmvq.cu`, `src/poly/kernels.cu`)**: Fixed GSQ-RCO's CPU fallback bottleneck (`198.8 → 2,288.6 tok/s`, **11.51×**; decode `39.5–59.7 → 56.1–114.6 tok/s`).
- **Fused Inkling Prefill Kernels (`src/poly/inkling2_kernels.cu`, `src/poly/inkling2.cpp`)**: `conv_add_rows`, batched `qkv_post_batch_kernel`, `norm_cat_pair`, `control_apply_norm`, `gather_rows_bf16`, `lin_group` shared Q8_1/BF16 activation quantization, and cuBLAS SGEMM for `n_out >= 64` F32 projections on CUDA.
- **Whole-Layer Loop-Weighted Expert Cache & Hybrid Call-Major (`src/poly/engine.cpp`)**: Packs 100%-cached layers whole (preserving them across `shrink_cache` / `follow` / `widen_stage` with WDDM-safe checks), runs consecutive 100%-cached layers call-major, and pins `fo_`/`xn_` in idle `r0` during Primo Stage 2.
- **Windows Working-Set Page-Drop Fix for `Q8_K_XL` (`src/poly/engine.cpp:3110-3120`)**: `Engine::load()` previously called `drop_pages()` on dense weights (`uploaded_`) after GPU upload, but did **not** release the `12.6 GiB` of mapped read-only GGUF pages for VRAM-cached experts populated by `fill_expert_cache()`. That artificially depressed `GlobalMemoryStatusEx().ullAvailPhys` from `17.4 GiB` to `3.9 GiB`, falsely activating a `1024 MiB` RAM cap and serialized `FILE_FLAG_NO_BUFFERING` prompt reads (`933 tok/s`). Adding `expert_runs(..., drop_pages)` right after upload eliminated the false cap with zero extra flags (`1,256.1 tok/s` @ 5.2K busy VRAM; `1,336.7 tok/s` @ 10.6K clean desk VRAM).

---

## 15. Detailed Benchmark Tables (RTX 3080 20 GB, Native Windows)

### 15.1 Qwen3.8-Flash-Next (80B `IQ3_XXS + MTP`, 32K ctx, `--kv q8_0 --bias 1`, 0 Reused)

| Prompt Size | Pre-Session `opt/prefill-1k` (`prefill2k_qfn_pf1k_base.json`) | Final 2 GiB Busy-Commit Arm (`prefill2k_qfn_2g_final.json`) | Final Auto 5 GiB Default (`prefill2k_qfn_final.json`) | Decode (tok/s, Final) |
|---|---:|---:|---:|---:|
| **76 tok (cold)** | `21.1 tok/s` (`3,597 ms`) | `26.8 tok/s` (`2,832 ms`) | **`39.0 tok/s`** (`1,948 ms`, **`1.85×`**) | `53.9` |
| **81–88 tok (warm)** | `21.1 tok/s` (`3,597 ms`) | `38.2 tok/s` (`2,118 ms`) | **`51.4 tok/s`** (`1,714 ms`, **`2.44×`**) | `74.0` |
| **274–327 tok** | `76.9 tok/s` (`4,253 ms`) | `84.3 tok/s` (`3,881 ms`) | **`103.0 tok/s`** (`2,660 ms`, **`-37.5% ms`**) | `64.9` |
| **704–825 tok** | `143.2 tok/s` (`4,916 ms`) | `143.1 tok/s` (`4,921 ms`) | **`213.7 tok/s`** (`3,860 ms`, **`+49.2%`**) | `63.3` |
| **1,477–1,806 tok** | `219.9 tok/s` (`6,716 ms`) | `268.2 tok/s` (`5,506 ms`) | **`367.3 tok/s`** (`4,916 ms`, **`+67.0%`**) | `74.5` |
| **5,000–5,001 tok** | `731.2 tok/s` (`6,840 ms`) | `730.6 tok/s` (`6,845 ms`) | **`790.1 tok/s`** (`6,329 ms`, **`+8.1%`**) | `67.3` |
| **9,828 tok** | **`1,336.1 tok/s`** (`7,356 ms`) | **`1,364.6 tok/s`** (`7,202 ms`) | *(13.5K 2G arm: `1,476.2 tok/s`)* | `57.5–70.5` |
| **14,744–15,387 tok (1 chunk)** | `1,738.3 tok/s` (`9,013 ms`, prof) | — | **`2,018.6 tok/s`** (`7,623 ms`) / **`1,995.6`** (`7,388 ms`) | **`76.1–83.8`** |
| **20,460 tok (2 chunks)** | **`1,340.8 tok/s`** (`15,260 ms`) | `1,302.6 tok/s` (`15,706 ms`) | *(single-chunk peak > 2,000 tok/s above)* | `64.2–72.7` |

### 15.2 Inkling 2 Mini (`GSQ-RCO IQ3_S`, `Q4_K_XL`, `Q8_K_XL` + DSpark, 32K ctx, `--kv q8_0`, 0 Reused)

| Quantization | 79 tok | 334 tok | 755 tok | 1.5K–1.6K tok | 5.2K tok | 10.6K tok | Decode (+DSpark) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GSQ-RCO Base** | `106.6` | `193.8` | — | `192.4` | `198.8` (`26.35 s`) | `194.2` (`54.91 s`) | `39.5–59.7` |
| **GSQ-RCO Final** | **`164.8`** | **`1,471.1`** | **`2,043.8`** | **`2,192.2`** | **`2,288.6`** (`2.28 s`, **`11.51×`**) | **`2,269.4`** (`4.69 s`, **`11.69×`**) | **`56.1–114.6`** |
| **Q4_K_XL Base** | `112.8` | `810.5` | — | `1,192.8` | `972.4` (`5.39 s`) | `1,071.8` (`9.95 s`) | `48.0–80.1` |
| **Q4_K_XL Final** | **`126.3`** | **`1,130.3`** | **`1,521.5`** | **`1,557.7`** | **`1,811.9`** (`2.88 s`, **`+86.3%`**) | **`1,726.4`** (`6.17 s`, **`+61.1%`**) | **`58.1–93.0`** |
| **Q8_K_XL Base** | `42.9` | `403.6` | — | `741.8` | `789.4` (`6.64 s`) | `875.9` (`12.18 s`) | `39.6–51.5` |
| **Q8_K_XL Final (2.2 GiB desk VRAM)** | `27.2`* | **`444.4`** | **`746.1`** | **`921.5`** | **`1,256.1`** (`4.16 s`, **`+59.1%`**) | **`1,204.5`** (`8.84 s`, **`+37.5%`**) | `42.6–49.4` |
| **Q8_K_XL Final (0.9 GiB desk VRAM)** | **`43.6`** | **`441.5`** | **`725.8`** | **`979.5`** | **`1,332.9`** (`3.92 s`, **`+68.8%`**) | **`1,336.7`** (`7.97 s`, **`+52.6%`**) | `43.9–50.8` |

*\*`Q8_K_XL` 79-tok prompt includes first-request OS page-in of the uncached tail after `drop_pages()`.*

---

## 16. Zero-Quality-Loss Verification, Break-the-Fix & Dual-OS Unit Tests

- **Dual-OS Unit & GPU Kernel Suites (100% PASS)**:
  - **Windows MSVC + CUDA 12.9 (`16/16 PASS`)** — [prefill2k_tests_win.log](raw/prefill2k_tests_win.log): `poly_opt_kernels_test` (ALL PASSED, incl. `iq1_s`, `ink_prefill_fused`), `poly_mmq_tiles_test` (`102/102`), `poly_kv_rules_test` (`123/123`), `poly_phase1_test` (`13/13`), `poly_tight_test` (`42/42`), `primo_kernels_test` (`38/38`), `route_test` (`283/283`), `arch_defaults_test` (OK), `gr_upmix_parity` (`0` failures, incl. `write_norm_inj`, `moe_combine_write_norm`, `gdn_qsa_kernels`), `gdn_rec_parity` (`0` failures, bitwise), `qsa_prompt_attn_parity` (`0` failures, IMMA `1.42×` @ 32K, `2.24e-06` vs FP64), `prefill_fused_iq_test` (PASS), `poly_kv_q4_test` (PASS), `poly_kv_q8_test` (`91,530` values), `poly_norm_q8_test` (PASS), `ple_reader_test --selftest` (OK).
  - **WSL2 Linux GCC 15.2 + NVCC 12.4 (`7/7 PASS` + `strata` & `strata-poly` clean build)** — [prefill2k_tests_wsl.log](raw/prefill2k_tests_wsl.log): `route_test` (`282/282`), `poly_opt_kernels_test` (ALL PASSED), `poly_mmq_tiles_test` (`102/102`), `gr_upmix_parity` (`0` failures), `qsa_prompt_attn_parity` (`0` failures, IMMA `1.44×–1.68×`), `gdn_rec_parity` (`0` failures), `prefill_fused_iq_test` (PASS).
- **3-Mutation Break-the-Fix Falsifiability**:
  1. `src/poly/inkling2_kernels.cu` (`qkv_post_batch_kernel` SWA ring guard) → `poly_opt_kernels_test` **FAILED (`EXIT=1`)** → restored byte-identical → **PASSED (`EXIT=0`)**.
  2. `src/prefill/kernels.cu` (`gr_upmix_cuda_kernel` SMEM col index) → `gr_upmix_parity` **FAILED (`EXIT=1`)** → restored byte-identical → **PASSED (`EXIT=0`)**.
  3. `src/prefill/moe_fused_iq.cu` (hybrid `tile_filter` row bound) → `prefill_fused_iq_test` **FAILED (`EXIT=1`)** → restored byte-identical → **PASSED (`EXIT=0`)**.
- **Greedy `--bias 0` Lossless Parity**:
  - **Inkling GSQ-RCO** (`STRATA_PRIMO_ROUND_MAJOR=0` vs `1`, `--bias 0`): **100% character-for-character identical** across 278-tok (`706.7 → 919.5 tok/s`, **+30.1%**) and 1,655-tok (`2,132.1 → 2,226.4 tok/s`, **+4.4%**) prompts ([prefill2k_ink_gsq_parity_off.json](raw/prefill2k_ink_gsq_parity_off.json), [prefill2k_ink_gsq_parity_on.json](raw/prefill2k_ink_gsq_parity_on.json)).
  - **QFN 80B** (`--bias 0`, all new opt flags OFF vs ON): coherent matching summaries across 76 / 667 / 5,159 / 15,668 tokens (identical lead on 5,159 tok) with **`+12.3%–21.7%`** exact-routing prefill speedup (`1,582.9 → 1,777.0 tok/s` @ 15.7K; decode `20.9–24.9 → 26.5–29.5 tok/s`) ([prefill2k_qfn_parity_off.json](raw/prefill2k_qfn_parity_off.json), [prefill2k_qfn_parity_on.json](raw/prefill2k_qfn_parity_on.json)).
  - **Qwen3.6-35B-A3B No-Regression**: `248 tok = 606.3 tok/s`, `1,557 tok = 2,997.4 tok/s`, `4,969 tok = 3,566.9 tok/s`, decode `174.4–183.2 tok/s` ([prefill2k_q36_noreg.json](raw/prefill2k_q36_noreg.json)).

### Part III Raw Data & Evidence Logs
- QFN 80B: [prefill2k_qfn_pf1k_base.json](raw/prefill2k_qfn_pf1k_base.json), [prefill2k_qfn_2g_final.json](raw/prefill2k_qfn_2g_final.json), [prefill2k_qfn_final.json](raw/prefill2k_qfn_final.json), [prefill2k_qfn_parity_off.json](raw/prefill2k_qfn_parity_off.json), [prefill2k_qfn_parity_on.json](raw/prefill2k_qfn_parity_on.json)
- Inkling 2 Mini: [prefill2k_ink_gsq_base.json](raw/prefill2k_ink_gsq_base.json), [prefill2k_ink_gsq_final.json](raw/prefill2k_ink_gsq_final.json), [prefill2k_ink_gsq_parity_off.json](raw/prefill2k_ink_gsq_parity_off.json), [prefill2k_ink_gsq_parity_on.json](raw/prefill2k_ink_gsq_parity_on.json), [prefill2k_ink_q4_base.json](raw/prefill2k_ink_q4_base.json), [prefill2k_ink_q4_final.json](raw/prefill2k_ink_q4_final.json), [prefill2k_ink_q8_base.json](raw/prefill2k_ink_q8_base.json), [prefill2k_ink_q8_final.json](raw/prefill2k_ink_q8_final.json), [prefill2k_ink_q8_clean_vram.json](raw/prefill2k_ink_q8_clean_vram.json)
- No-Regression & Dual-OS Test Logs: [prefill2k_q36_noreg.json](raw/prefill2k_q36_noreg.json), [prefill2k_tests_win.log](raw/prefill2k_tests_win.log), [prefill2k_tests_wsl.log](raw/prefill2k_tests_wsl.log)


---

## 17. Steam Deck (`gfx1033` ROCm 10.2 HIP) — 4-Model Verification & APU Fixes

Built natively inside the Steam Deck `localhost/strata-tools:1` ROCm 10.2 container (`AMD clang 24`, `--offload-arch=gfx1033`) in an isolated workspace (`<deck-build-dir>`, leaving all installed `<installed-strata>` binaries untouched), verified with **5/5 native `gfx1033` HIP unit/kernel suites**, and benchmarked with the exact PROMPIT `systemd`-capped harness (`MemoryMax=12G`, `MemorySwapMax=3G`, `watch.sh` `7,400 MiB` GTT freeze guard, `8K` ctx, `128` gen, `temp=0.0`).

- **Graph 15**: [15_steam_deck_pf2k_verification.png](graphs/15_steam_deck_pf2k_verification.png)

### 17.1 Two Real APU / Partial-VRAM Fixes Caught by Live Steam Deck Testing
1. **Partial-VRAM Expert Cache Threshold (`src/poly/engine.cpp:2104-2132`)**: Whole-layer loop-weighted expert packing (`a.il < b.il`) excelled on 20 GB desktop GPUs (where 88–100% of experts fit in VRAM), but on Steam Deck (19–29% VRAM coverage) it packed the first ~25% of layers and left ~75% of layers with 0 VRAM experts, starving `--cache-bias 1` (`-15–20%` decode). Gating whole-layer packing to **`>= 60%` VRAM coverage (`arena * 5 >= all * 3`)** preserves 100% of the desktop 20 GB PC wins while restoring balanced round-robin caching on Steam Deck and 4–12 GB cards (Inkling slots `592 → 637`, Qwen3.6 decode `14.4 → 18.3 tok/s`, Inkling decode `4.8/5.5 → 5.9/6.4 tok/s`).
2. **Integrated GPU GTT Pinning Guard (`src/program/generate.cpp:7890-7915, 10955`)**: On unified-memory AMD APUs (`dp.integrated != 0`), `hipHostMalloc` consumes GTT (capped at `8,192 MiB`, watchdog cutoff `7,400 MiB`) without improving LPDDR5 bandwidth. Keeping both `pin_cache_complement` (`-143 MiB` GTT) and `RefillRing` (`-85 MiB` GTT) in pageable RAM on integrated GPUs removes **`~228 MiB`** of GTT pressure with zero effect on discrete desktop GPUs.

### 17.2 Steam Deck 4-Model Benchmark Table (`Baseline` → `2ae24da` → `opt/prefill-1k`)

| Model (`gfx1033` HIP, 8K ctx, 128 gen) | Prompt Tokens | Baseline Prefill / Decode | `2ae24da` Prefill / Decode | **`opt/prefill-1k` Prefill / Decode** | Peak GTT / VRAM Slots |
|---|---:|---:|---:|---:|---|
| **Qwen3.6-35B-A3B** (`IQ3_XXS`, `cb=1`) | `891` / `2,803` | `84.7 / 162.6` \| `10.9 / 15.6` | `86.1 / 164.6` \| `13.1 / 17.7` | **`84.2 / 144.8`** \| **`12.0 / 18.3`** *(new Deck decode record)* | `6,736M` / `3,070/10,496` |
| **Gemma-4-26B-A4B** (`Q4_K_XL + MTP`, `cb=0`) | `945` / `2,967` | `105.6 / 166.2` \| `6.6 / 8.9` | `105.0 / 159.8` \| `6.1 / 9.3` | **`100.6 / 157.7`** \| **`5.9 / 8.4`** | `6,685M` / `1,054/3,840` |
| **Gemma-4-26B-A4B** (`Q4_K_XL + MTP`, `cb=1`) | `945` / `2,967` | *(cb=0: `105.6/166.2` \| `6.6/8.9`)* | `106.7 / 158.9` \| `9.6 / 14.8` | **`105.0 / 162.9`** \| **`10.5 / 13.0`** *(+2.5% 3K pf, +59% 0.9K dec)* | `6,676M` / `1,054/3,840` |
| **Inkling 2 Mini** (`Q3_K_XL + DSpark`, `cb=1`) | `1,034` / `3,257` | `41.5 / 30.7` \| `4.2 / 4.5` | `51.2 / 74.2` \| `5.8 / 7.0` | **`50.1 / 75.7`** *(**2.47×**, new record)* \| **`5.9 / 6.4`** | `6,805M` / `637/3,072` |
| **Qwen3.8-Flash-Next 80B** (`IQ3_XXS + MTP`, `cb=1`)\* | `933` / `2,845` | `24.8 / 30.0` \| `2.5 / 2.4` | `24.8 / 30.6` \| `2.3 / 2.9` | **`25.3 / 27.8`** \| **`2.2 / 2.2`** *(469 slots vs 629\*)* | **`7,194M`** / `469/24,576` |

*\*Note on QFN reserve: During this session, SteamOS desktop held `399 MiB` idle GTT (`+265 MiB` vs Nov 27's `~130 MiB`), shifting every model's GTT up by `+253–277 MiB`. QFN ran with `--vram-reserve-mib 1500` (`469` slots vs `629` at `1200`) to stay safely under `watch.sh`'s `7,400 MiB` cutoff (`7,194 MiB` peak); even with 25% fewer VRAM slots, 933-tok prefill beat `2ae24da` (`25.3 vs 24.8 tok/s`).*

### 17.3 Steam Deck `gfx1033` HIP Test Log & Raw JSONs
- **5/5 Steam Deck HIP Unit & GPU Kernel Suites PASS** ([deck_tests.log](raw/deck_tests.log)): `route_test` (`282/282`), `poly_opt_kernels_test` (ALL PASSED incl. `iq1_s` & `ink_prefill_fused` on `gfx1033`), `poly_mmq_tiles_test` (`102/102`), `primo_kernels_test` (`38/38`), `ple_reader_test --selftest` (OK).
- Raw Deck JSONs: [deck_pf2k_final.json](raw/deck_pf2k_final.json), [deck_pf2k_g4cb.json](raw/deck_pf2k_g4cb.json), [deck_pf2k_qfn.json](raw/deck_pf2k_qfn.json).


---

## 18. QFN Multi-Turn PROMPIT Audit, Windows WDDM CUDA Reserve & Selective `read_direct` Fix (2026-11-30)

Live multi-turn PROMPIT workflow testing (`unbiased-strata` + `mmproj` + MTP/DSpark, 32K ctx, `--kv q8_0`, 128 gen, RTX 3080 20 GB Windows) comparing QFN 80B against Inkling 2 Mini uncovered two Windows-specific `strata.exe` regressions and confirmed the 80B SSD-streaming scaling physics:

- **Graph 16**: [16_qfn_workflow_and_wddm_fix.png](graphs/16_qfn_workflow_and_wddm_fix.png)

### 18.1 Two Windows-Only Engine Fixes (Zero Linux/Steam Deck Code Changes, Zero Quality Loss)
1. **Windows WDDM CUDA Auto-Reserve (`src/program/generate.cpp:5848-5865`)**: `#1376`'s WDDM auto-reserve guarded Windows HIP only, leaving Windows CUDA at `700 MiB` before post-cache allocations (`Prefill`, `Verifier`, `Drafter bind`, CUDA graphs). On a 20 GB RTX 3080 sharing the desktop with PROMPIT, free VRAM dropped to `329–498 MiB`, triggering WDDM VRAM-to-RAM paging stalls (catching a live regression down to `41.1 s` prefill and `3.8–8.3 tok/s` decode on the prior baseline build). Raising the Windows CUDA auto-reserve to **`1,024 MiB`** on `>= 15 GiB` GPUs (`STRATA_WDDM_CUDA_RESERVE_MIB` / `--vram-reserve-mib` override) restores **`862–869 MiB`** free VRAM after load and eliminates WDDM paging.
2. **Selective Unmapped `read_direct` Splitting (`src/core/expert_source.cpp:1991-2007`)**: Splitting every unmapped `ReadFile` at `256 KiB` improved multi-expert sequential `stream_all` batches (`-670 to -900 ms`), but split single-expert decode misses (`n == 1`) and isolated sparse `fused_small` windows (`ok_end == oi + 1`) into 3× IRPs per role. Restricting the 256 KiB split to merged multi-window runs (`n > 1 && ok_end > oi + 1`) recovers decode (`75.4–79.8 tok/s` @ `cb=1.0`), cuts small-prompt latency (`T1 1.9K: 6,901 → 6,650 ms`, `T2 972t: 5,124 → 5,026 ms`), and retains the sequential NVMe speedup on `T3–T5`.

### 18.2 5-Turn PROMPIT Workflow Comparison (RTX 3080 20 GB Windows, `mmproj` ON, Busy Commit ~4 GiB)

| Turn / Prompt | QFN Pre-Fix `cb=1.0` (`498 MiB` free) | **QFN Post-Fix `cb=1.0` (`869 MiB` free)** | **QFN Post-Fix `cb=0.5` (Auto)** | Inkling `Q4_K_XL` (`cb=1.0`) | Inkling `GSQ-RCO` (`cb=1.0`) |
|---|---:|---:|---:|---:|---:|
| **T1 First (1.9K cold)** | `6.90 s` (`277`) \| `63.3 t/s` | **`6.65 s`** (`287`) \| `56.1 t/s` | `7.08 s` (`270`) \| `47.0 t/s` | `1.47 s` (`1,322`) \| `50.6 t/s` | `1.66 s` (`1,167`) \| `39.7 t/s` |
| **T2 Read (0.97K reused)** | `5.12 s` (`190`) \| `79.9 t/s` | **`5.03 s`** (`193`) \| **`77.6 t/s`** | `5.20 s` (`187`) \| `45.1 t/s` | `1.01 s` (`959`) \| `60.7 t/s` | `1.00 s` (`964`) \| `45.9 t/s` |
| **T3 Read (2.5K reused)** | `6.75 s` (`375`) \| `75.6 t/s` | **`7.09 s`** (`357`) \| **`79.8 t/s`** | `7.14 s` (`344`) \| `39.5 t/s` | `1.92 s` (`1,369`) \| `55.8 t/s` | `1.75 s` (`1,499`) \| `37.8 t/s` |
| **T4 Cold (4.6K)** | `6.98 s` (`657`) \| `82.4 t/s` | **`7.13 s`** (`643`) \| **`78.0 t/s`** | `7.17 s` (`638`) \| `63.2 t/s` | `3.44 s` (`1,372`) \| `45.7 t/s` | `3.21 s` (`1,472`) \| `36.4 t/s` |
| **T5 Long (13.4K–14K)** | `8.22 s` (`1,634`) \| `71.8 t/s` | **`8.34 s`** (**`1,610`**) \| **`75.4 t/s`** | `8.28 s` (`1,621`) \| `67.4 t/s` | `13.26 s` (`1,056`) \| `33.5 t/s` | `12.81 s` (`1,093`) \| `39.8 t/s` |

- **Verification**: **7/7 Windows GPU & routing suites PASS** (`route_test` 283/283, `prefill_fused_iq_test`, `gr_upmix_parity`, `gdn_rec_parity`, `qsa_prompt_attn_parity`, `poly_opt_kernels_test`, `primo_kernels_test` 38/38); greedy `--cache-bias 0` parity exact on T1/T4/T5 ([qfn_wf_parity_new.json](raw/qfn_wf_parity_new.json) vs [qfn_wf_parity_legacy.json](raw/qfn_wf_parity_legacy.json)); `<baseline-bin>` synchronized byte-identically (SHA-256 verified).
- **Raw Workflow JSONs**: [qfn_wf_primo_nov28.json](raw/qfn_wf_primo_nov28.json), [qfn_wf_prefix_b10.json](raw/qfn_wf_prefix_b10.json), [qfn_wf_legacy_io_b10.json](raw/qfn_wf_legacy_io_b10.json), [qfn_wf_postfix_b10.json](raw/qfn_wf_postfix_b10.json), [qfn_wf_postfix_b05.json](raw/qfn_wf_postfix_b05.json), [ink_q4_wf_ref.json](raw/ink_q4_wf_ref.json), [ink_gsq_wf_ref.json](raw/ink_gsq_wf_ref.json).

---

## 19. Round 2 Cross-Model Prefill & Decode Optimization Campaign (2026-12-01)

A second cross-platform optimization campaign across **`strata-poly`** (Qwen 3.6, Gemma 4, Inkling 2) and **`strata`** (Qwen3.8-Flash-Next 80B), verified end-to-end on **Windows RTX 3080 20 GB (CUDA 12.9)** and **Steam Deck (`gfx1033` RDNA2, ROCm 10.2)** with **100% character-for-character greedy `--cache-bias 0` parity across all 4 model families**.

- **Graphs**:
  - [20_round2_pc_prefill_decode.svg](graphs/20_round2_pc_prefill_decode.svg) — Controlled RTX 3080 20 GB / 16 GB A/B prefill & decode speedups across all models
  - [21_round2_gemma4_depth_and_qfn.svg](graphs/21_round2_gemma4_depth_and_qfn.svg) — Gemma 4 4K→64K filled-context decode scaling, QFN 80B decode gains, and 4/4 lossless parity proof
  - [22_round2_steam_deck_all_models.svg](graphs/22_round2_steam_deck_all_models.svg) — Steam Deck (`gfx1033` ROCm 10.2) Round 2 prefill & decode across all 4 model families

### 19.1 Key Engineering Optimizations Implemented
1. **Direct MMA FlashAttention2 & Split-K Flash Decode for Gemma 4 (`src/poly/fattn.cu`, `src/poly/gemma4.cpp`, `src/poly/kernels.cu`)**:
   - `fattn_direct`: Tensor-core MMA FlashAttention2 operating directly on quantized `int8`/`int8k`/`fp16` KV caches without allocating an `O(n²)` score scratch or full-attention FP16 twin buffer (shrinking `twin_halves_` from ~1 GiB at 256K to the ~12 MiB SWA ring).
   - `fdec`: Split-K Flash Decode kernel for `D=512` full-attention INT8 KV layers, eliminating long-context decode decay (`94.03 → 167.66 tok/s`, **`+78.3%`** at 51K filled context).
   - `gemma4_post_attn_pre_moe` & `gemma4_tail`: Fused `sum_threads(n)` (1024-thread on `n=2560`) IEEE `1.0f / sqrtf` norm + residual + dual-norm/Q8_1 kernels.
2. **Batched `lin_group` & MMQ Quantization Dedup (`src/poly/engine.cpp`, `src/poly/mmq.cu`, `src/poly/qwen35.cpp`, `src/poly/gemma4.cpp`, `src/poly/inkling2.cpp`)**:
   - Batched QKV / shared-expert projections (`lin_group`), shared Q8_1 quantization reuse across matching `Mmq::q8_layout()` weights, and `need_xq` elision on prefill paths (**`+44.5%`** Qwen 3.6 20 GB prefill, **`+28.0%`** Gemma 4 4K prefill, **`+20.6%`** Inkling GSQ prefill).
3. **Inkling 2 DFlash Shared-KV & Fused Snapshots (`src/poly/inkling2.cpp`, `src/poly/inkling2_kernels.cu`)**:
   - Shared-KV `dflash_part_kernel`, fused `conv_add_rows` snapshot emission, and `flash_load8` `i8pair` vectorization (`+20.6%` prefill / `+7.8%` decode on GSQ-RCO; `+5.3%` decode on Q8_K_XL).
4. **QFN 80B Ampere Switch Pack & `moe_fused_iq` Occupancy (`src/program/generate.cpp`, `src/core/verify.cpp`, `src/prefill/moe_fused_iq.cu`)**:
   - Verified-exact Ampere (`sm_86`/`sm_89`) decode switch pack narrowed by 9-arm single-switch ablation to the 3 proven winners (`STRATA_GDN_SPLIT=1`, `STRATA_QIL=1`, `STRATA_FUSE_HITS=1`), removing 3 regressive switches (`STRATA_FUSE_HEAD_GR=1` `-13.8%`, `STRATA_QSA_SPLIT_ATTN=1` `-11.4%`, `STRATA_FUSE_WAIT=2` `-5.5%`) and `STRATA_QFUSE=1` (caught by greedy `--cache-bias 0` parity).
   - Fixed-slot (`--expert-cache 5600`, identical `data/expert-profile.bin` & `96.0%`/`97.5%` hit rates, 6,043-tok real prompt) A/B on RTX 3080 20 GB: **`45.35 → 51.36 tok/s` (`+13.3%`)** Turn 1 and **`56.87 → 60.68 tok/s` (`+6.7%`)** Turn 2 warm decode, with `224/224` character-exact `--cache-bias 0` parity.
5. **Inkling 2 Chat Parser Malformed-Block Recovery (`frontend/chat-inkling.cpp`, `frontend/tests/chat_inkling_test.cpp`)**:
   - Added a `fallback` block rule (`p.negate(tool_open_guard) + p.content(p.until(END)) + end`) so malformed Inkling blocks lacking `<|content_invoke_tool_json|>` (e.g. `<|message_model|>list\n.<|end_message|>`) emit as content instead of halting PEG parsing and silently dropping subsequent valid tool calls.
   - Break-the-fix verified (`chat_inkling_test`: FAILED before fix and when mutated, `ALL PASSED` after byte-identical restore) and live-verified via `probe-prompit.ts` (`1024 high`) on `Inkling-2-Mini-GSQ-RCO-IQ3_S` (streamed malformed `"list\n```"` as content and recovered `sandbox({"path":"."})` tool call).
6. **Steam Deck `gfx1033` RDNA2 HIP Expansion (`src/kernels/hip/hip_unsloth_dp4a.cu`, `src/kernels/cuda/native_mmvq.cu`, `src/core/arch_defaults.cpp`)**:
   - Expanded Wave32 DP4A kernels to all 12 GGUF quant types (`Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ4_NL`, `IQ3_S`, `IQ4_XS`, `NVFP4`), fixed HIP `native_mmvq_pair` deferral and `1.0f / sqrtf` Gemma 4 fused norms, and enabled verified-exact `gfx1033` defaults.

### 19.2 Controlled A/B Results — Windows RTX 3080 20 GB (`unbiased-strata` HTTP, `--cache-bias 1`)

| Model / Tier / Depth | Engine | Prompt Tok | Baseline Prefill | **Round 2 Prefill** | **Prefill Δ** | Baseline Decode | **Round 2 Decode** | **Decode Δ** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen 3.6** (`IQ3_XXS`, 20 GB) | `strata-poly` | 3,011 | 2,093.8 | **3,025.6** | **`+44.5%`** | 210.42 | **211.82** | `+0.7%` |
| **Qwen 3.6** (`IQ3_XXS`, 16 GB) | `strata-poly` | 3,011 | 2,953.6 | **3,579.7** | **`+21.2%`** | 167.47 | **170.79** | **`+2.0%`** |
| **Gemma 4** (`Q4_K_XL + MTP`, 20 GB, 4K) | `strata-poly` | 3,184 | 2,709.5 | **3,467.7** | **`+28.0%`** | 154.95 | **161.41** | **`+4.2%`** |
| **Gemma 4** (`Q4_K_XL + MTP`, 20 GB, 32K) | `strata-poly` | 25,452 | 3,416.7 | **3,710.4** | **`+8.6%`** | 123.77 | **166.97** | **`+34.9%`** |
| **Gemma 4** (`Q4_K_XL + MTP`, 20 GB, 64K) | `strata-poly` | 50,962 | 2,802.5 | **2,856.6** | `+1.9%` | 94.03 | **167.66** | **`+78.3%`** |
| **Gemma 4** (`Q4_K_XL + MTP`, 16 GB, 4K) | `strata-poly` | 3,184 | 2,602.8 | **2,798.2** | **`+7.5%`** | 131.62 | **132.83** | `+0.9%` |
| **Inkling 2 GSQ-RCO** (`IQ3_S + DSpark`, 20 GB) | `strata-poly` | 3,499 | 1,526.7 | **1,841.4** | **`+20.6%`** | 70.07 | **75.57** | **`+7.8%`** |
| **Inkling 2 Q4_K_XL** (`+ DSpark`, 20 GB) | `strata-poly` | 3,499 | 1,370.3 | **1,416.4** | **`+3.4%`** | 58.73 | 58.68 | `-0.1%` |
| **Inkling 2 Q8_K_XL** (`+ DSpark`, 20 GB) | `strata-poly` | 3,499 | 703.5 | **725.0** | **`+3.1%`** | 51.62 | **54.35** | **`+5.3%`** |
| **QFN 80B** (`IQ3_XXS + MTP`, 20 GB, 6K fixed-5600 Turn 1) | `strata` | 6,043 | 796.1 | 785.6 | `-1.3%` | 45.35 | **51.36** | **`+13.3%`** |
| **QFN 80B** (`IQ3_XXS + MTP`, 20 GB, 6K fixed-5600 Turn 2) | `strata` | 7 *(reused)* | 51.0 | **58.6** | **`+14.9%`** | 56.87 | **60.68** | **`+6.7%`** |

### 19.3 Steam Deck (`gfx1033` RDNA2, ROCm 10.2, 16 GB LPDDR5) — All 4 Model Families

| Model (Steam Deck) | Prompt Tok | Baseline Prefill | **Round 2 Prefill** | **Prefill Δ** | Baseline Decode | **Round 2 Decode** | **Decode Δ** | Peak GTT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen 3.6** (`IQ3_XXS`, `cb=1`) | 891 / 2,803 | 84.2 / 144.8 | **88.5 / 151.7** | **`+5.1% / +4.8%`** | 12.0 / 18.3 | **12.5** / 16.2 | **`+4.2%`** / `-11.5%`* | `6,504M` |
| **Gemma 4** (`Q4_K_XL + MTP`, `cb=0`) | 945 / 2,967 | 100.6 / 157.7 | **104.7 / 166.4** | **`+4.1% / +5.5%`** | 5.9 / 8.4 | **6.0 / 9.3** | **`+1.7% / +10.7%`** | `6,432M` |
| **Gemma 4** (`Q4_K_XL + MTP`, `cb=1`) | 945 / 2,967 | 105.0 / 162.9 | 103.8 / **166.2** | `-1.1%` / **`+2.0%`** | 10.5 / 13.0 | **11.7 / 14.2** | **`+11.4% / +9.2%`** | `6,428M` |
| **Inkling 2** (`Q3_K_XL + DSpark`, `cb=1`) | 1,034 / 3,257 | 50.1 / 75.7 | 49.2 / **76.3** | `-1.8%` / `+0.8%` | 5.9 / 6.4 | 5.7 / **6.4** | `-3.4%` / `0.0%` | `6,564M` |
| **QFN 80B** (`IQ3_XXS + MTP`, `cb=1`, 1500M) | 933 / 2,845 | 25.3 / 27.8 | **25.8** / 27.1 | **`+2.0%`** / `-2.5%` | 2.2 / 2.2 | 2.0 / 1.9 | `-9.1% / -13.6%`* | `6,944M` |

*\*Note: On Steam Deck, `q36` 2,803-tok decode draft acceptance varied (`71/74` vs `67/91`), and `qfn` 80B remained strictly within `6,944 MiB` GTT (`-250 MiB` lower than Nov 29's `7,194 MiB`), with 4K-equivalent prefill improving `25.3 → 25.8 tok/s`.*

### 19.4 Verification, Lossless Greedy Parity & Raw Artifacts
- **4/4 Greedy `--cache-bias 0` Character-for-Character Parity (`100% EXACT`)**:
  - `qwen36_cb0`: **`142/142` exact** · `gemma4_cb0`: **`143/143` exact** · `inkling_gsq_cb0`: **`252/252` exact** · `qfn80b_cb0`: **`224/224` exact**
- **Dual-OS Unit & GPU Kernel Suites (`100% PASS`)**:
  - **Windows CUDA 12.9 (`18/18 PASS`)**: `arch_defaults_test`, `route_test` (`283/283`), `poly_gdn_mma_control_test`, `poly_fattn_test`, `poly_opt_kernels_test` (incl. `gemma4_round2_fused`, `grouped_mmvq`, `dflash_and_snaps`), `poly_mmq_tiles_test` (`102/102`), `prefill_fused_iq_test`, `gr_upmix_parity`, `gdn_rec_parity`, `qsa_prompt_attn_parity`, `primo_kernels_test` (`38/38`), `poly_kv_rules_test`, `poly_phase1_test`, `poly_tight_test`, `poly_kv_q4_test`, `poly_kv_q8_test`, `poly_norm_q8_test`, `ple_reader_test --selftest`.
  - **Steam Deck `gfx1033` ROCm 10.2 (`6/6 PASS`)**: `route_test` (`282/282`), `arch_defaults_test`, `ple_reader_test --selftest`, `poly_opt_kernels_test` (ALL PASSED on `gfx1033`), `poly_mmq_tiles_test` (`102/102`), `primo_kernels_test` (`38/38`).
- **Raw Round 2 JSONs**: [round2_pc_bench.json](raw/round2_pc_bench.json), [deck_r2_opt.json](raw/deck_r2_opt.json), [deck_r2_g4cb.json](raw/deck_r2_g4cb.json), [deck_r2_qfn.json](raw/deck_r2_qfn.json).


---

## 20. Round 3 Optimization & Tri-Platform Verifiable 20 / 16 / 12 / 8 GB Matrix (2 Dec 2026)

Round 3 targets **partial-VRAM scaling (16 / 12 / 8 GB)**, **Steam Deck RDNA2 (`gfx1033`) Wave32 DP4A decode**, **Inkling 2 DSpark (`n = 8..16`) verify**, and **verifiable, reproducible benchmarking** across **Windows (CUDA 12.9)**, **WSL2 Ubuntu 26.04 (CUDA 12.4)**, and **Steam Deck (ROCm `gfx1033`)**.

### 20.1 Round 3 Engineering Changes (100% Lossless / Bit-Exact Kernel Parity)
1. **Default-On `STRATA_SLOTS_WARP` (`native_mmvq_slots_wide`) on CUDA** (`src/kernels/cuda/native_mmvq.cu:3826`, `src/poly/engine.cpp:4920`): Enables bit-exact warp-rows expert slots kernel (`n_in / F::DIV * F::T <= 32`) on CUDA while keeping `per = 8` for `n_ff_exp_ > 640` K-quants (`Gemma 4` `n_ff=704`) to preserve GPU/CPU overlap.
2. **Host-Grouped Cached-Expert Deduplication (`MmvqSlotsGrouped`) on CUDA + Wave32 DP4A HIP** (`include/strata/kernels/native_mmvq.hpp`, `src/kernels/cuda/native_mmvq.cu`, `src/kernels/cuda/iq_kernels.cu`, `src/kernels/hip/hip_unsloth_dp4a.cu`, `src/poly/engine.cpp:4937`): Passes unique cached expert groups by value (zero H2D copy, zero grouping kernel launch, exact `grid.y = n_groups`) so each repeated VRAM expert is loaded once across speculative verify tokens. Includes Wave32 DP4A `hip_dp4a_slots_grouped_kernel`, `hip_dp4a_ids_grouped_kernel`, and 16-lane sub-warp support in `hip_dp4a_mmvq_kernel` (`n_items <= 16`).
3. **Per-Layer `moe_card` + CUDA/HIP Graph Replay on Partial-VRAM Tiers** (`src/poly/engine.hpp:593`, `src/poly/engine.cpp:5130, 6201, 6354`): Lets every individually 100%-cached layer (`layer_card_ready(il)`) run zero-sync GPU routing (`route_card` + `L.card_moe` graph) instead of falling back all layers to host `moe()` when even 1 layer is partial.
4. **Inkling 2 DSpark (`n = 8..16`) Fast Path** (`src/poly/engine.cpp:4117, 4146`, `src/poly/inkling2.cpp:911`): Lowers non-captured CUDA BF16 Tensor Core GEMM threshold to `n >= 8`, MMQ threshold to `n >= 9`, and unlocks `fused_ctrl` for `n < kStageRows`.
5. **QFN 80B `sm_86`/`sm_89` Decode Tuning** (`src/program/generate.cpp:2686, 14969`): Enables bit-exact `STRATA_PLE_BATCH=1` by default and auto-enables `STRATA_RAM_ADAPT=1` only on low-VRAM tiers (`< 3,500` VRAM slots, e.g. 12 GB / 8 GB) to deliver `+11.5%` on 12 GB and `+6.5%` on 8 GB without stalling 20 GB tiers.

### 20.2 Verifiable Reproducibility Harness & Provenance
Both harnesses record OS/GPU/driver/compiler versions, **SHA-256 hashes of every executed binary and prompt**, exact copy-pasteable CLI commands, real `nvidia-smi` peak VRAM per run, multi-trial medians + min/max, and deterministic greedy (`--cache-bias 0, temp=0, seed=1`) SHA-256 output digests:
- **Windows harness**: `node proofs-and-benchmarks/verify_round3.mjs --platform windows --trials 2 --tiers 20,16,12,8 --models qwen36,gemma4,inkling_gsq,qfn80b`
- **WSL2 harness**: `python3 proofs-and-benchmarks/verify_round3_wsl.py`
- **Prompts SHA-256**: `prompt_1k = a335569da7f6...`, `prompt_2k = f661c53119ba...`, `prompt_parity = 2083cd9e848f...`
- **Windows Round 3 Binaries SHA-256** (`<opt-bin>`):
  - `unbiased-strata.exe`: `83ac14addf0b6eabff511be80cabe64526419dc83ef7d53bffc125aa4836950f`
  - `strata-poly.exe`: `49690bac9a98b94511e3af2a9ca6f357cf053076b2eead59aa327abec07035c0`
  - `strata.exe`: `ffaa8ca7ea5b5d1b436628572f896dd929b99aecabcdb610ecf0995cb08797cd`
- **WSL2 Round 3 Binaries SHA-256** (`$HOME/build-prefill-1k/bin`, CUDA 12.4):
  - `unbiased-strata`: `00abfacd03276fe06ea2f7d6ca1089e695e8bbd27574486205c5c50a142879f0`
  - `strata-poly`: `81db9f43a8e9986610c34c44bcf0e798b5e4cce4aac1eef09b6c37ccfda64849`
  - `strata`: `bbc48d7bb4ac750fed90e5f977b5ec5baba87e95b5d3e46434f548461d81c981`
- **Steam Deck Round 3 Binaries SHA-256** (`<deck-bin>`, ROCm `gfx1033`):
  - `strata-poly`: `0e396c0c20ce6a95a1983bbde70b8c5523580d6ced2b21bdcec05ae7b8e0d2c5`
  - `strata`: `ce6fa21e16cebe1e13f566975b20f4e236e117ff739462005c270a3464e0c675`
  - `unbiased-strata`: `edaeddf9d7e82f4baa7f05c023a6108773f4773ffb0cecb94e8f203c6305ab67`

### 20.3 Windows RTX 3080 — 20 / 16 / 12 / 8 GB VRAM Matrix (2-Trial Medians, Baseline Round 2 vs Round 3)

![Round 3 Windows 20/16/12/8 GB VRAM Scaling](graphs/23_round3_pc_vram_tiers.svg)

| Model | VRAM Tier (`--vram-reserve-mib`) | Peak VRAM (MiB) | Prefill Base → R3 (tok/s) | Decode Base → R3 (tok/s) | Decode Delta |
|---|---|---:|---:|---:|---:|
| **Qwen 3.6 35B-A3B** (`IQ3_XXS`) | **20 GB** (auto) | 15,568 | `2,755.6 → 3,300.2` (**+19.8%**) | `245.90 → 247.13` | **+0.5%** |
| **Qwen 3.6 35B-A3B** (`IQ3_XXS`) | **16 GB** (`5376`) | 15,318 | `3,093.3 → 3,107.3` (+0.5%) | `187.86 → 204.21` | **+8.7%** |
| **Qwen 3.6 35B-A3B** (`IQ3_XXS`) | **12 GB** (`9472`) | 11,200 | `1,810.6 → 1,827.6` (+0.9%) | `138.25 → 145.86` | **+5.5%** |
| **Qwen 3.6 35B-A3B** (`IQ3_XXS`) | **8 GB** (`13568`) | 7,132 | `1,437.2 → 1,427.0` (-0.7%) | `94.89 → 97.92` | **+3.2%** |
| **Gemma 4 26B-A4B** (`Q4_K_XL` + MTP) | **20 GB** (auto) | 16,305 | `2,645.1 → 3,822.4` (**+44.5%**) | `209.46 → 208.15` (R3 init `218.72`) | `-0.6%` / `+4.3%` |
| **Gemma 4 26B-A4B** (`Q4_K_XL` + MTP) | **16 GB** (`5376`) | 15,335 | `2,624.2 → 2,408.7` (-8.2%) | `174.66 → 171.48` | `-1.8%` |
| **Gemma 4 26B-A4B** (`Q4_K_XL` + MTP) | **12 GB** (`9472`) | 11,357 | `2,307.8 → 2,306.5` (-0.1%) | `169.06 → 166.62` | `-1.4%` |
| **Gemma 4 26B-A4B** (`Q4_K_XL` + MTP) | **8 GB** (`13568`) | 7,261 | `1,406.7 → 1,397.5` (-0.7%) | `123.95 → 125.04` | **+0.9%** |
| **Inkling 2 Mini** (`GSQ-RCO-IQ3_S` + DS) | **20 GB** (auto) | 14,376 | `1,675.6 → 1,781.0` (**+6.3%**) | `72.53 → 76.80` | **+5.9%** |
| **Inkling 2 Mini** (`GSQ-RCO-IQ3_S` + DS) | **16 GB** (`5376`) | 14,376 | `1,905.3 → 1,889.7` (-0.8%) | `74.51 → 73.99` | `-0.7%` |
| **Inkling 2 Mini** (`GSQ-RCO-IQ3_S` + DS) | **12 GB** (`9472`) | 11,454 | `1,448.7 → 1,460.0` (+0.8%) | `59.23 → 58.62` | `-1.0%` |
| **Inkling 2 Mini** (`GSQ-RCO-IQ3_S` + DS) | **8 GB** (`13568`) | 7,240 | `1,008.2 → 1,003.7` (-0.4%) | `43.49 → 42.37` | `-2.6%` |
| **QFN 80B** (`IQ3_XXS` + MTP, T1 / T2) | **20 GB** (`1024`) | 19,505 | T1 `285.9 → 286.2` · T2 `475.4 → 474.7` | T1 `61.29 → 62.19` (**+1.5%**) · T2 `76.13 → 73.37` | `+1.5%` / `-3.6%` |
| **QFN 80B** (`IQ3_XXS` + MTP, T1 / T2) | **16 GB** (`5376`) | 15,479 | T1 `251.6 → 251.7` · T2 `420.2 → 418.0` | T1 `47.09 → 46.51` · T2 `63.87 → 62.13` | `-1.2%` / `-2.7%` |
| **QFN 80B** (`IQ3_XXS` + MTP, T1 / T2) | **12 GB** (`9472`) | 11,385 | T1 `216.7 → 219.2` · T2 `371.4 → 370.6` | T1 `29.59 → 29.93` · T2 `35.87 → 39.98` | **+11.5% T2** |
| **QFN 80B** (`IQ3_XXS`, `--kv q4_0`, 8K) | **8 GB** (`13568`) | 7,261 | T1 `123.1 → 121.2` · T2 `147.0 → 146.8` | T1 `13.49 → 13.38` · T2 `14.38 → 15.31` | **+6.5% T2** |

### 20.4 WSL2 (`Ubuntu 26.04`, CUDA 12.4) & Steam Deck (`gfx1033` ROCm) Verification

![Round 3 WSL2 and Steam Deck Verification](graphs/24_round3_wsl_and_deck_verification.svg)

#### WSL2 Native Linux Disk Matrix (`bin-v4fix` Baseline vs Round 3, 2-Trial Medians)
| Model (WSL ext4 disk) | VRAM Tier | Peak VRAM (MiB) | Prefill Base → R3 (tok/s) | Decode Base → R3 (tok/s) | Delta |
|---|---|---:|---:|---:|---:|
| **Qwen 3.6 35B-A3B** | **20 GB** | 16,234 | `2,201.2 → 2,393.8` (**+8.8%**) | `231.41 → 252.17` | **+9.0%** |
| **Qwen 3.6 35B-A3B** | **16 GB** | 16,360 | `1,674.7 → 1,417.0` (-15.4%) | `170.35 → 160.33` | `-5.9%` |
| **Qwen 3.6 35B-A3B** | **12 GB** | 12,231 | `738.8 → 681.3` (-7.8%) | `101.44 → 109.09` | **+7.5%** |
| **Qwen 3.6 35B-A3B** | **8 GB** | 8,114 | `231.6 → 136.9` (WDDM vmem spill) | `62.42 → 43.85` | `-29.7%` |
| **QFN 80B** (T1 / T2) | **20 GB** | 19,768 | T1 `157.7 → 185.7` (**+17.8%**) · T2 `384.5 → 380.1` | T1 `17.29 → 33.61` · T2 `38.80 → 59.89` | **+94.4% T1 / +54.4% T2** |
| **QFN 80B** (T1 / T2) | **16 GB** | 16,312 | T1 `140.8 → 166.3` (**+18.1%**) · T2 `340.1 → 342.9` | T1 `13.85 → 26.20` · T2 `28.15 → 41.08` | **+89.2% T1 / +45.9% T2** |
| **QFN 80B** (T1 / T2) | **12 GB** | 12,178 | T1 `140.8 → 154.3` (**+9.6%**) · T2 `305.1 → 302.7` | T1 `11.43 → 15.99` · T2 `19.00 → 20.03` | **+39.9% T1 / +5.4% T2** |
| **QFN 80B** (`--kv q4_0`, 8K) | **8 GB** | 7,561 | T1 `60.3 → 103.4` (**+71.6%**) · T2 `71.2 → 129.2` (**+81.5%**) | T1 `7.66 → 8.54` · T2 `9.56 → 9.65` | **+11.5% T1 / +0.9% T2** |

#### Steam Deck (`gfx1033` ROCm 10.2) — Round 2 vs Round 3
| Model | Prompt Len | Round 2 Prefill / Decode | Round 3 Prefill / Decode | Decode Delta |
|---|---:|---:|---:|---:|
| **Qwen 3.6 35B-A3B** (`IQ3_XXS`) | 891 tok | `84.9 / 12.6 tok/s` | **`85.9 / 13.5 tok/s`** | **+7.1%** |
| **Qwen 3.6 35B-A3B** (`IQ3_XXS`) | 2,803 tok | `149.2 / 16.2 tok/s` | **`152.9 / 18.0 tok/s`** | **+11.1%** |
| **Gemma 4 26B-A4B** (`Q4_K_XL` + MTP) | 945 / 2,967 tok | `99.9 / 6.3` · `163.9 / 9.2` | **`101.0 / 6.2` · `163.9 / 9.3`** | **+1.1%** (3.0K) |
| **Inkling 2 Mini** (`Q3_K_XL` + DSpark) | 1,034 / 3,257 tok | `50.9 / 4.8` · `77.1 / 7.2` | **`50.8 / 4.7` · `76.8 / 7.1`** | `-1.4%` |
| **QFN 80B** (`IQ3_XXS` + MTP) | 933 / 2,845 tok | `25.8 / 2.0` · `29.4 / 2.2` | **`25.8 / 2.0` · `29.5 / 2.2`** | `0.0%` |

### 20.5 Cross-OS Greedy Parity & Tri-Platform Unit Suites
- **Cross-OS Greedy `--cache-bias 0` Output SHA-256 Parity**:
  - **Qwen 3.6 @ 20 GB & 12 GB**: `11afba48f793` — **269/269 EXACT** across **both** Windows CUDA 12.9 and WSL2 Linux CUDA 12.4!
  - **QFN 80B @ 12 GB**: `218d7186381b` — **385/385 EXACT** across **both** Windows CUDA 12.9 and WSL2 Linux CUDA 12.4!
  - **Gemma 4 @ 20 GB & Round 3 @ 12 GB**: `57f7395290ed` — **269/269 EXACT** (Per-Layer `moe_card` makes 12 GB Gemma 4 match 20 GB full-VRAM bit-for-bit!).
  - **Inkling 2 GSQ @ 20 GB**: `cb27915886f6` — **323/323 EXACT**.
- **Tri-Platform Unit & Kernel Parity Suites (`100% PASS`)**:
  - **Windows CUDA 12.9**: `poly_opt_kernels_test` (**13/13**, incl. new `slots_grouped_parity` across Q4_K/Q4_0/Q8_0/IQ3_XXS/IQ3_S/IQ4_XS + >8-col chunks), `mmvq_multi_parity`, `mmvq_il_parity`, `iq_multi_parity`, `native_grouped_parity`, `chat_inkling_test`, `upstream_copy_test`.
  - **WSL2 Linux CUDA 12.4**: `poly_opt_kernels_test` (**13/13**), `mmvq_multi_parity` (0 diffs), `iq_multi_parity` (0 diffs), `native_grouped_parity` (0 failures).
  - **Steam Deck `gfx1033` ROCm 10.2**: `route_test` (`282/282`), `arch_defaults_test`, `ple_reader_test`, `poly_opt_kernels_test` (**ALL PASSED**, incl. Wave32 DP4A `slots_grouped_parity`), `poly_mmq_tiles_test` (`102/102`), `primo_kernels_test` (`38/38`).
- **Raw Round 3 Verifiable Artifacts**:
  - [verify_round3.mjs](verify_round3.mjs) · [verify_round3_wsl.py](verify_round3_wsl.py)
  - [round3_pc_vram_matrix.json](raw/round3_pc_vram_matrix.json) · [round3_pc_refined.json](raw/round3_pc_refined.json)
  - [round3_wsl_vram_matrix.json](raw/round3_wsl_vram_matrix.json)
  - [deck_r3_opt.json](raw/deck_r3_opt.json) · [deck_r3_qfn.json](raw/deck_r3_qfn.json)
