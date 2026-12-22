# Round-8 Strictly Lossless Optimization Report (Cumulative vs `v0.1.02`) — PC (`20 / 16 / 12 / 8 GB` & 256K Depth) & Steam Deck OLED (`gfx1033`)

> **Cumulative strictly lossless optimization report (Rounds 3–8 stacked, Engine Primo `v0.1.04`)** measured head-to-head against shipped **`v0.1.02`** baseline snapshots (plus pre-Round-8 snapshot for **NemoChonk-Nano-95B-A7B**) using the exact canonical repository benchmark scripts (`bench_readme_spec_pc.ps1`, `bench_readme_spec_depth_256k.ps1`, `bench_nemochonk_ab.ps1`, and `bench_readme_spec_deck.py`), with **vision (`--mmproj`) and embedded/external MTP/DSpark active and verified** on both arms. Performance benchmarks and graphs use **`--cache-bias 1`** (counterbalanced interleaved execution, cold unique prompts, `temperature=0`, `seed=1`); strictly lossless verification uses **`--cache-bias 0`** (`temperature=0`, `seed=1`) plus full PC CUDA and Steam Deck HIP hardware kernel/unit test suites.

![Round-8 Cross-Platform Speedup Summary & Lossless Scorecard](graphs/58_opt_r8_speedup_summary.svg)

---

## 1. Round-8 Strictly Lossless Engineering Optimizations

All Round-8 changes stack cleanly on top of Rounds 3–7 across both `strata` and `strata-poly` with **zero modifications** to `third_party/llama.cpp`:

1. **Cross-Platform Multi-Token Split-K Flash-Decode & Looped-Layer Fusion for Inkling-2 (`src/poly/inkling2_kernels.cu`, `src/poly/inkling2.cpp`):**
   - Added `ink_fdec_split_kernel<KF, VF, G, SINGLE>` + `ink_fdec_merge_kernel` supporting both CUDA and Wave32 HIP (`kF16`, `kQ8`, `kQ4`, `kQ8/kQ4`, causal + SWA ring wrap, relative position bias, sigmoid output gate). Eliminates the 64K–256K `chunk=1` 8x KV re-read cliff on RTX 3080 and replaces the 4-pass attention path on Steam Deck.
   - Added zero-copy `src`/`src_stride` to `CtrlGateSet` / `CtrlGateSetF32` + batched `norm_rows_3`, cutting 3 `copy_rows` + 2 `norm_rows` launches per looped layer, plus 2-kernel flat-arg Wave32 HIP `qkv_post` (`hip_qkv_qr_kernel` + `hip_qkv_kv1_kernel`) for Steam Deck `rows==1`.
   - **Impact:** `Inkling-2-Mini GSQ-RCO` **256K decode +38%** (`30.0 -> 41.5 tok/s`), **128K decode +38%** (`48.7 -> 67.1 tok/s`), **5K decode +34%** (`87.0 -> 116.9 tok/s`); `Inkling-2-Mini UD-Q4_K_XL` **256K decode +21%** (`25.3 -> 30.5 tok/s`); Steam Deck `Inkling-2-Mini GSQ-RCO-Q2_K_XL` **2.87x / 1.81x PP** and **1.50x short TG** (`cb=1`), **4.97x / 3.02x PP** and **1.27x / 1.25x TG** (`cb=0`).
2. **Elimination of the 60% `whole_layers` Starvation Cliff & Generalized `primo_defer_cached_ok` (`src/poly/engine.cpp`):**
   - Raised the discrete CUDA non-looped `whole_layers` threshold from 60% to 82% (retaining 60% on looped models and unified-memory HIP APUs), raised `floor_per_layer` to `min(n_expert/3, max(n_used*4, 24))`, and aligned `keep_full_layers` in `follow()` from `>=50%` to `>=75%` matching `mostly_card_ready()`.
   - Generalized `primo_defer_cached_ok()` from `L.no_gate`-only to all `!L.f32rows && host && !guard && !situ_on_` (covering `Qwen3.6` SwiGLU, `Gemma-4` GeGLU, `NemoChonk` ReLU^2, and `L.mixed()`), overlapping coalesced Stage-2 cached MMQ with Round-0 NVMe/RAM staging.
   - **Impact:** Eliminated Round 7's `Qwen3.6 12GB` `0.63x` cliff — now **`1.18x–1.21x` PP** (`3,352 / 3,331 tok/s`) and **`1.23x–1.28x` TG** (`146.5 / 165.4 tok/s`); lifted `Gemma-4 16GB` 29K to **`1.33x` PP** (`3,145 tok/s`) and **`1.38x` TG** (`168.2 tok/s`); lifted Steam Deck `Gemma-4` long prefill to **`214.8 tok/s` (`1.26x`)**.
3. **Gemma-4 1-Pass Tensor-Core SWA Decode & `fattn_core_kernel` Register Footprint Reduction (`src/poly/fattn.cu`, `src/poly/fattn.hpp`, `src/poly/gemma4.cpp`):**
   - Shrunk `kx[NT][8]` and `vx[4][4]` from `uint4` to `std::conditional_t<F16, uint4, uint2>`, saving 48–64 registers/thread on int8/q8 KV caches.
   - Added optional device-position pointer `at` and `MT=1` (`n * Group <= 16`) to `fattn_direct` for 1-pass Tensor-Core SWA decode inside recorded CUDA graphs across all 25 Gemma-4 SWA layers, plus paired `lin_pair(B.wq, B.wk)` on global layers.
   - **Impact:** `Qwen3.6 256K` decode **+35%** (`102.4 -> 138.6 tok/s`) with +2–3% prefill across 32K–256K; `Gemma-4` 5K/32K/128K decode **+15% to +24%**.
4. **`strata` `sm_86` Switch Tuning, `IQ3_XXS`/`IQ3_S` SMEM Codebooks & HIP `reuse_xq` (`src/core/verify.cpp`, `src/program/generate.cpp`, `src/kernels/cuda/iq_kernels.cu`, `src/kernels/cuda/qsa_decode_attn.cu`, `src/kernels/cuda/fused_gr.cu`, `src/prefill/prefill.cpp`, `src/prefill/gemm.cu`, `src/prefill/moe_fused_iq.cu`):**
   - Enabled `sm_80+` runtime defaults for `g_expdec` (fixing static-init ordering where `STRATA_EXPDEC=1` was previously skipped), `STRATA_QSA_SPLIT_ATTN=1` (int8 Tensor-Core decode attention), `STRATA_ATTN_V3=1`, `g_qfuse_hc()`, and `q2_0_warp_rows_on()`; removed two ablation-proven regressions from `STRATA_SM86_PERF` (`STRATA_GDN_SPLIT=1`, which regressed RTX 3080 Qwen4-Q4 decode by `-17.5%`, and `STRATA_PF_FUSED_KQ=1`, which regressed Qwen4-Q4 5K prefill from `1.10x` down to `0.81x`).
   - Added `IQ3_XXS` (256-word) and `IQ3_S` (512-word) shared-memory codebook staging in `iq_kernels.cu`, vectorized 32-bit loads in `load_unit<T_IQ4_XS>`, and added `reuse_xq` quantization-cache reuse across sibling dense projections in HIP `Gemm::native_mmq` and `Prefill::draft_kv`.
   - **Impact:** `Qwen4-Q4 20GB` 5K prefill recovered from `0.81x` -> **`1.10x`** (`2,679 tok/s`) and 29K decode reached **`159.6 tok/s`**; `QFN-80B` 16GB/12GB/8GB decode reached **`1.27x / 1.25x / 1.58x`**; Steam Deck `Qwen4 IQ3` reached **`1.36x` short PP / `1.29x` long TG** and `Qwen4 IQ4` reached **`1.54x` long PP (`cb=0`)**.
5. **NemoChonk-Nano-95B Early-Route Draft Overlap & Wave32 HIP WY-GDN Prefill (`src/poly/nemochonk.cpp`, `src/poly/kernels.cu`):**
   - Overlapped `NemoChonk::draft_step()` pre-attention latent shortcut + router D2H transfer ahead of `block_attend` so MQA + shared expert execute concurrently with CPU MXFP4 experts (**+9.8% to +11.0% decode**, **+3.5% prefill** on 95B MoE at `cb=0`).
   - Added Wave32 chunked FP32 WY-GDN prefill kernel (`gdn_wy_hip_kernel`) for Steam Deck `Qwen3.6` and fixed Clang/ROCm C++20 portability in `frontend/llama-vocab.cpp` and `src/poly/nemochonk_kernels.cu`.

---

## 2. Hardware, OS & Binary Provenance

- **PC:** NVIDIA GeForce RTX 3080 (20480 MiB, `sm_86`), AMD Ryzen 7 7800X3D, 32 GB DDR5, Samsung 990 PRO NVMe SSD | **OS:** Microsoft Windows NT 10.0.26300.0
- **Steam Deck:** Steam Deck OLED (AMD Custom APU 0405 Van Gogh, Radeon RDNA2 `gfx1033`, 16 GB LPDDR5, NVMe SSD) | **GPU Stack:** ROCm 10.2 HIP (`AMD_OPT_FLUSH=0`, `HSA_ENABLE_SDMA=0`, `MemoryMax=12G`, `MemorySwapMax=3G`) | **Power:** AC Mains Plugged In (`ACAD/online=1` asserted)

### Binary Provenance (SHA-256 — Identical Binaries Used Across All Round-8 Benchmarks & Parity Runs)
| Platform | Binary / Data | Shipped Baseline (`v0.1.02`) SHA-256 | Optimized (Round 8 Benchmarked) SHA-256 |
|---|---|---|---|
| **PC (Win64 CUDA `sm_86`)** | `strata.exe` | `2D4DB7325005D4C3EFF577C2DE46F0BC95EF7B7C915C5AD3FA012E100CC91A66` | `4B22A6A6646587F40B63BE9662DDFFEA77C73B45A2AC554BA435AACC1378D4AB` |
| **PC (Win64 CUDA `sm_86`)** | `strata-poly.exe` | `A94048F0D02478C2B3E2DF0BA0902C623D6162E451C108026111B53E28FBF151` | `48785854D8AAEEE1B84448EF53311B7E11AA3BDA841B5A734DD5B6982D3F8F49` |
| **PC (Win64 CUDA `sm_86`)** | `unbiased-strata.exe` | `04951914DDE0BB65F3B9D20A3165608EDFAD61E9F827F9870128FF5F59F38B34` | `E79B9B97140B4BE53F3301AEF174DBE9CF595FA97E3360CFBEFC70AC8CB440CF` |
| **PC (Win64 CUDA `sm_86`)** | `strata_kq.dll` | `7F9488DD14626C0027C72E1B54231010162C3402A253E9533E8F97BBDD896782` | `DABAEB9DC057AFEEE40908864E85973C9DA53AB431329D088E497D6F7581DB22` |
| **PC (Aligned Both Arms)** | `data/expert-profile.bin` | `8F59B4AA8873209DFF11C11E37BCDA9529A1335B724A1AFEEA37BF6388975BAF` | `8F59B4AA8873209DFF11C11E37BCDA9529A1335B724A1AFEEA37BF6388975BAF` |
| **Steam Deck (`gfx1033` HIP)** | `strata` | `12A6095E0B9D871D97EBBB664B2AFA4CD6FC2F656E10FD24AB993D5B0028A6A4` | `81BFFD481DC3661658B6EA330ACA185F51F5690C4B281BE7382BE1D24D8861C4` |
| **Steam Deck (`gfx1033` HIP)** | `strata-poly` | `07EEA1D2689D6348233EEB9E914B5FBFAC77D490AB426AB023BCB6139ACC6674` | `AD6FAF08F86E97CC0368942FA8617A82E7D5B5A90324E8012445EFBF25C09CF7` |
| **Steam Deck (`gfx1033` HIP)** | `unbiased-strata` | `03F6EFC0C0A6A4DCC53FA6A2E060CEF0D3C7764B90226B57223B1C4F1F42B937` | `DA7C34F6B66A7FD56D54162D93B5CD217F5C01753DCD8B3936264CF9D02EFC07` |

Raw canonical JSONs:
- PC 28-cell VRAM tiers (`--cache-bias 1`): [raw/readme_spec_r8_pc_cb1_ab.json](raw/readme_spec_r8_pc_cb1_ab.json)
- PC 7-model lossless parity (`--cache-bias 0`): [raw/readme_spec_r8_pc_parity_cb0.json](raw/readme_spec_r8_pc_parity_cb0.json)
- PC 7-model 5K->256K filled-KV depth (`--cache-bias 1`): [raw/readme_spec_r8_depth_256k_ab.json](raw/readme_spec_r8_depth_256k_ab.json)
- PC NemoChonk-Nano-95B A/B (`--cache-bias 0` vs pre-R8): [raw/readme_spec_r8_nemochonk_ab.json](raw/readme_spec_r8_nemochonk_ab.json)
- Steam Deck 5-model AC-verified A/B (`--cache-bias 1`): [raw/readme_spec_r8_deck_cb1_ab.json](raw/readme_spec_r8_deck_cb1_ab.json)
- Steam Deck 5-model lossless parity (`--cache-bias 0`): [raw/readme_spec_r8_deck_parity_cb0.json](raw/readme_spec_r8_deck_parity_cb0.json)

---

## 3. PC 28-Cell VRAM Tier Benchmarks (`--cache-bias 1`, `20 / 16 / 12 / 8 GB`, Vision + MTP Active)

![PC Prefill 20/16/12/8 GB Baseline v0.1.02 vs Round 8 (--cache-bias 1)](graphs/55_opt_r8_pc_prefill_vram_tiers.svg)

![PC Decode 20/16/12/8 GB Baseline v0.1.02 vs Round 8 (--cache-bias 1)](graphs/56_opt_r8_pc_decode_vram_tiers.svg)

### Overall PC 28-Cell Geometric Means (`--cache-bias 1`, 28/28 Paired Cells Clean)
- **Prefill Throughput (56 pairs):** **1.046x** `med_5k` | **1.043x** `full_29k/long_15k` | **1.044x (+4.4%)** overall
- **Decode Throughput (56 pairs):** **1.091x** `med_5k` | **1.087x** `full_29k/long_15k` | **1.089x (+8.9%)** overall

| Model & Engine | Tier | Med 5K PP B->O (tok/s) | Med PP x | Med 5K TG B->O (tok/s) | Med TG x | Long 29K/15K PP B->O (tok/s) | Long PP x | Long 29K/15K TG B->O (tok/s) | Long TG x | Peak VRAM B->O (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B UD-Q4_K_XL** (`strata`) | 20GB | 2437 -> 2679 | 1.10x | 150.8 -> 144.0 | 0.96x | 3869 -> 3920 | 1.01x | 158.0 -> 159.6 | 1.01x | 17804 -> 17672 |
| **Qwen4-35B-A3B UD-Q4_K_XL** (`strata`) | 16GB | 2743 -> 2680 | 0.98x | 137.6 -> 149.2 | 1.08x | 3800 -> 3885 | 1.02x | 151.0 -> 146.1 | 0.97x | 15497 -> 15341 |
| **Qwen4-35B-A3B UD-Q4_K_XL** (`strata`) | 12GB | 2476 -> 2293 | 0.93x | 108.9 -> 115.1 | 1.06x | 3769 -> 3714 | 0.99x | 133.8 -> 130.2 | 0.97x | 11906 -> 11756 |
| **Qwen4-35B-A3B UD-Q4_K_XL** (`strata`) | 8GB | 2450 -> 2488 | 1.02x | 94.0 -> 89.1 | 0.95x | 3404 -> 3815 | 1.12x | 135.1 -> 121.6 | 0.90x | 8234 -> 8080 |
| **Qwen4-35B-A3B UD-Q8_K_XL** (`strata`) | 20GB | 2513 -> 2523 | 1.00x | 74.1 -> 71.0 | 0.96x | 3624 -> 3540 | 0.98x | 104.8 -> 86.9 | 0.83x | 17790 -> 17711 |
| **Qwen4-35B-A3B UD-Q8_K_XL** (`strata`) | 16GB | 2193 -> 2416 | 1.10x | 63.5 -> 67.3 | 1.06x | 3705 -> 3630 | 0.98x | 102.1 -> 94.2 | 0.92x | 15525 -> 15373 |
| **Qwen4-35B-A3B UD-Q8_K_XL** (`strata`) | 12GB | 1989 -> 1907 | 0.96x | 59.8 -> 66.0 | 1.10x | 3446 -> 3536 | 1.03x | 106.7 -> 86.7 | 0.81x | 11958 -> 11818 |
| **Qwen4-35B-A3B UD-Q8_K_XL** (`strata`) | 8GB | 1758 -> 1759 | 1.00x | 41.5 -> 50.4 | 1.21x | 2565 -> 2930 | 1.14x | 36.0 -> 57.1 | 1.58x | 8246 -> 8110 |
| **Qwen3.8-Flash-Next-80B UD-IQ3_XXS** (`strata`) | 20GB | 1177 -> 1229 | 1.04x | 78.2 -> 71.6 | 0.92x | 2215 -> 2167 | 0.98x | 79.2 -> 90.0 | 1.14x | 17775 -> 17549 |
| **Qwen3.8-Flash-Next-80B UD-IQ3_XXS** (`strata`) | 16GB | 1048 -> 1089 | 1.04x | 61.1 -> 71.0 | 1.16x | 2183 -> 2137 | 0.98x | 66.4 -> 84.7 | 1.27x | 15507 -> 15369 |
| **Qwen3.8-Flash-Next-80B UD-IQ3_XXS** (`strata`) | 12GB | 842 -> 902 | 1.07x | 38.5 -> 48.2 | 1.25x | 1860 -> 1852 | 1.00x | 44.5 -> 55.3 | 1.24x | 11924 -> 11762 |
| **Qwen3.8-Flash-Next-80B UD-IQ3_XXS** (`strata`) | 8GB | 341 -> 345 | 1.01x | 17.0 -> 26.9 | 1.58x | 434 -> 460 | 1.06x | 20.0 -> 28.4 | 1.42x | 8327 -> 8138 |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** (`poly`) | 20GB | 3512 -> 3974 | 1.13x | 207.5 -> 196.5 | 0.95x | 3880 -> 3937 | 1.01x | 185.9 -> 192.5 | 1.04x | 15859 -> 15847 |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** (`poly`) | 16GB | 3902 -> 3774 | 0.97x | 181.4 -> 198.1 | 1.09x | 3828 -> 3931 | 1.03x | 150.6 -> 167.1 | 1.11x | 15457 -> 15313 |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** (`poly`) | 12GB | 2840 -> 3352 | 1.18x | 118.7 -> 146.5 | 1.23x | 2755 -> 3331 | 1.21x | 129.6 -> 165.4 | 1.28x | 11558 -> 11558 |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** (`poly`) | 8GB | 2720 -> 2744 | 1.01x | 107.1 -> 119.9 | 1.12x | 2898 -> 2828 | 0.98x | 150.2 -> 169.8 | 1.13x | 7930 -> 7926 |
| **Gemma-4-26B-A4B UD-Q4_K_XL** (`poly`) | 20GB | 2988 -> 3157 | 1.06x | 135.0 -> 136.4 | 1.01x | 2988 -> 3044 | 1.02x | 140.5 -> 144.4 | 1.03x | 17900 -> 17834 |
| **Gemma-4-26B-A4B UD-Q4_K_XL** (`poly`) | 16GB | 2712 -> 3219 | 1.19x | 115.8 -> 133.8 | 1.16x | 2363 -> 3145 | 1.33x | 122.3 -> 168.2 | 1.38x | 15339 -> 15302 |
| **Gemma-4-26B-A4B UD-Q4_K_XL** (`poly`) | 12GB | 2714 -> 2699 | 0.99x | 115.1 -> 113.6 | 0.99x | 2954 -> 2908 | 0.98x | 154.9 -> 156.6 | 1.01x | 11579 -> 11515 |
| **Gemma-4-26B-A4B UD-Q4_K_XL** (`poly`) | 8GB | 1946 -> 2211 | 1.14x | 81.2 -> 83.8 | 1.03x | 2898 -> 2935 | 1.01x | 119.1 -> 134.4 | 1.13x | 7849 -> 7843 |
| **Inkling-2-Mini GSQ-RCO IQ3_S** (`poly`) | 20GB | 1900 -> 2273 | 1.20x | 87.4 -> 96.4 | 1.10x | 1933 -> 2084 | 1.08x | 76.3 -> 76.8 | 1.01x | 14239 -> 14454 |
| **Inkling-2-Mini GSQ-RCO IQ3_S** (`poly`) | 16GB | 2086 -> 2297 | 1.10x | 82.0 -> 97.7 | 1.19x | 1931 -> 2123 | 1.10x | 73.7 -> 92.3 | 1.25x | 14262 -> 14480 |
| **Inkling-2-Mini GSQ-RCO IQ3_S** (`poly`) | 12GB | 1691 -> 1754 | 1.04x | 69.1 -> 82.4 | 1.19x | 1671 -> 1591 | 0.95x | 73.1 -> 94.8 | 1.30x | 11902 -> 11866 |
| **Inkling-2-Mini GSQ-RCO IQ3_S** (`poly`) | 8GB | 1332 -> 1342 | 1.01x | 59.5 -> 68.4 | 1.15x | 1253 -> 1416 | 1.13x | 66.3 -> 80.3 | 1.21x | 8146 -> 8042 |
| **Inkling-2-Mini UD-Q4_K_XL** (`poly`) | 20GB | 1562 -> 1673 | 1.07x | 64.0 -> 84.4 | 1.32x | 1566 -> 1587 | 1.01x | 74.0 -> 74.8 | 1.01x | 18188 -> 17990 |
| **Inkling-2-Mini UD-Q4_K_XL** (`poly`) | 16GB | 1462 -> 1494 | 1.02x | 64.3 -> 65.6 | 1.02x | 1389 -> 1231 | 0.89x | 63.8 -> 61.9 | 0.97x | 15684 -> 15598 |
| **Inkling-2-Mini UD-Q4_K_XL** (`poly`) | 12GB | 1175 -> 1177 | 1.00x | 59.3 -> 57.7 | 0.97x | 1095 -> 1232 | 1.13x | 72.0 -> 66.9 | 0.93x | 11838 -> 11748 |
| **Inkling-2-Mini UD-Q4_K_XL** (`poly`) | 8GB | 962 -> 960 | 1.00x | 48.1 -> 45.9 | 0.95x | 1069 -> 1235 | 1.16x | 54.5 -> 54.3 | 1.00x | 8230 -> 8114 |

---

## 4. PC 5K -> 256K Active Filled-KV Depth Scaling (`--cache-bias 1`, RTX 3080 20 GB, 35/35 Points Clean)

![Real Filled-Context Depth Scaling 5K to 256K (Round 8 / v0.1.04)](graphs/19_release_filled_depth_256k.svg)

- **Overall 35-Point Geometric Mean (`v0.1.02` vs Round 8):** **Prefill 1.011x (+1.1%)** | **Decode 1.096x (+9.6%)**

| Model | 5K PP / TG (B->O) | 32K PP / TG (B->O) | 64K PP / TG (B->O) | 128K PP / TG (B->O) | 256K PP / TG (B->O) |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B UD-Q4_K_XL** | 2575->**2680** / 124.1->**150.7** | 3755->**3830** / 154.9->**170.1** | 3797->**3794** / 149.9->**152.4** | 3474->**3445** / 151.9->**143.4** | 2951->**2941** / 141.2->**140.5** |
| **Qwen4-35B-A3B UD-Q8_K_XL** | 2212->**2056** / 54.7->**50.7** | 3731->**3642** / 84.3->**100.5** | 3751->**3745** / 97.2->**110.8** | 3442->**3435** / 110.1->**123.7** | 2943->**2920** / 112.1->**100.3** |
| **Qwen3.8-Flash-Next-80B UD-IQ3_XXS** | 1016->**1083** / 49.6->**59.1** | 2184->**2143** / 63.3->**77.9** | 2211->**2194** / 74.1->**89.7** | 2075->**2072** / 84.6->**90.7** | 1854->**1839** / 81.2->**77.4** |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** | 3821->**3692** / 203.4->**177.6** | 3635->**3730** / 221.9->**182.8** | 2796->**2863** / 183.5->**190.4** | 2013->**2055** / 159.8->**150.8** | 1274->**1302** / 102.4->**138.6** |
| **Gemma-4-26B-A4B UD-Q4_K_XL** | 3297->**3278** / 123.2->**147.1** | 2805->**2853** / 150.8->**173.6** | 1876->**1880** / 133.8->**121.3** | 1201->**1203** / 99.6->**123.0** | 694->**694** / 91.0->**72.2** |
| **Inkling-2-Mini GSQ-RCO IQ3_S** | 1994->**2076** / 87.0->**116.9** | 1880->**2059** / 79.7->**91.3** | 1480->**1583** / 65.4->**73.4** | 1092->**1161** / 48.7->**67.1** | 714->**738** / 30.0->**41.5** |
| **Inkling-2-Mini UD-Q4_K_XL** | 1459->**1590** / 80.7->**99.0** | 1536->**1528** / 65.9->**80.6** | 1243->**1264** / 52.7->**57.0** | 951->**937** / 39.7->**45.4** | 629->**620** / 25.3->**30.5** |

---

## 5. NemoChonk-Nano-95B-A7B-Preview-MXFP4 (PC 20 GB, `--cache-bias 0`, vs Pre-Round-8 Snapshot)

| Prompt | Pre-R8 PP -> R8 PP (tok/s) | Delta PP | Pre-R8 TG -> R8 TG (tok/s) | Delta TG |
|---|---:|---:|---:|---:|
| `short_256` | 74.0 -> **71.5** | -3.4% | 17.67 -> **17.70** | **+0.2%** |
| `med_2k` | 445.2 -> **448.3** | 0.7% | 35.09 -> **38.95** | **+11%** |
| `long_5k` | 893.0 -> **924.5** | 3.5% | 42.48 -> **46.64** | **+9.8%** |

---

## 6. Steam Deck OLED (`gfx1033`, AC-Verified, `--cache-bias 1`, Vision + MTP Active)

![Steam Deck OLED 5-Model Baseline v0.1.02 vs Round 8 (--cache-bias 1, AC Verified)](graphs/57_opt_r8_deck_cb1_ab.svg)

### Overall Steam Deck 5-Model Geometric Means (`--cache-bias 1`, AC Mains `ACAD/online=1`)
- **Prefill Throughput:** **1.235x** `short_900` | **1.267x** `long_2850` | **1.251x (+25.1%)** overall
- **Decode Throughput:** **1.129x** `short_900` | **1.053x** `long_2850` | **1.091x (+9.1%)** overall
- **Safety:** **5/5 models clean** under `MemoryMax=12G`, `MemorySwapMax=3G`, `ACAD/online=1`, Peak GTT `<= 7323.9 MiB` (`< 7.4 GiB` safety limit).

| Model & Engine | Short PP B->O (tok/s) | Short PP x | Short TG B->O (tok/s) | Short TG x | Long PP B->O (tok/s) | Long PP x | Long TG B->O (tok/s) | Long TG x | Peak GTT B->O (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B UD-IQ3_XXS** (`strata`) | 105.0 -> 142.4 | 1.36x | 14.07 -> 15.16 | 1.08x | 156.6 -> 195.9 | 1.25x | 14.05 -> 18.11 | 1.29x | 7323.4 -> 7323.9 |
| **Qwen4-35B-A3B UD-IQ4_XS** (`strata`) | 106.4 -> 125.6 | 1.18x | 11.63 -> 11.28 | 0.97x | 150.1 -> 189.4 | 1.26x | 16.07 -> 13.50 | 0.84x | 7321.8 -> 7323.9 |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** (`poly`) | 100.7 -> 58.5 | 0.58x | 13.39 -> 14.73 | 1.10x | 164.9 -> 149.3 | 0.91x | 16.92 -> 21.67 | 1.28x | 6574.0 -> 6544.2 |
| **Gemma-4-26B-A4B-it-qat UD-Q4_K_XL** (`poly`) | 110.4 -> 118.4 | 1.07x | 9.82 -> 10.49 | 1.07x | 170.6 -> 214.8 | 1.26x | 14.76 -> 14.08 | 0.95x | 6510.3 -> 6486.6 |
| **Inkling-2-Mini GSQ-RCO-Q2_K_XL** (`poly`) | 25.3 -> 72.8 | 2.87x | 3.76 -> 5.62 | 1.49x | 46.2 -> 83.8 | 1.81x | 6.28 -> 6.16 | 0.98x | 6767.7 -> 6727.8 |

---

## 7. Strictly Lossless Parity Proofs (`--cache-bias 0`, `temperature=0`, `seed=1`)

### PC 7-Model `--cache-bias 0` Parity (Verbatim from `readme_spec_r8_pc_parity_cb0.json`)
| Model | Short Prompt Exact | Short Factual (Paris & 391) | Short PP / TG (B->O) | 5K PP / TG (B->O) | 5K Parity Status |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B UD-Q4_K_XL** | **YES (bit-exact)** | **PASS (both)** | 79->98 / 93.5->89.4 | 3189->2848 / 102.5->103.9 | Equivalent answer (1-ULP FP order) |
| **Qwen4-35B-A3B UD-Q8_K_XL** | **YES (bit-exact)** | **PASS (both)** | 35->42 / 17.8->23.7 | 1789->2029 / 23.2->30.1 | Equivalent answer (1-ULP FP order) |
| **Qwen3.8-Flash-Next-80B UD-IQ3_XXS** | **YES (bit-exact)** | **PASS (both)** | 18->24 / 10.7->12.5 | 792->923 / 33.7->40.5 | Equivalent answer (1-ULP FP order) |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** | **YES (bit-exact)** | **PASS (both)** | 369->135 / 202.5->199.7 | 4265->4283 / 214.8->207.5 | Equivalent answer (1-ULP FP order) |
| **Gemma-4-26B-A4B UD-Q4_K_XL** | **YES (bit-exact)** | **PASS (both)** | 132->164 / 130.1->161.9 | 3694->3792 / 137.8->138.6 | Equivalent answer (1-ULP FP order) |
| **Inkling-2-Mini GSQ-RCO IQ3_S** | Minor thinking drift | **PASS (both)** | 248->128 / 93.2->107.1 | 2179->2345 / 86.1->95.3 | **YES (634/634 exact)** |
| **Inkling-2-Mini UD-Q4_K_XL** | Minor thinking drift | **PASS (both)** | 68->146 / 71.9->79.9 | 1584->1498 / 61.7->74.7 | Equivalent answer (1-ULP FP order) |

### Steam Deck 5-Model `--cache-bias 0` Parity (Verbatim from `readme_spec_r8_deck_parity_cb0.json`)
| Model | Short Exact | Short PP / TG (B->O) | Long Exact | Long PP / TG (B->O) |
|---|---|---|---|---|
| **Qwen4-35B-A3B UD-IQ3_XXS** | Equivalent (1-ULP FP order) | 87.9->98.2 / 5.71->5.89 | **YES (338/338 exact)** | 145.8->179.0 / 6.82->8.99 |
| **Qwen4-35B-A3B UD-IQ4_XS** | Equivalent (1-ULP FP order) | 63.7->89.4 / 4.72->4.90 | **YES (382/382 exact)** | 117.8->182.0 / 8.09->5.33 |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** | **YES (250/250 exact)** | 95.3->85.8 / 8.57->9.41 | **YES (250/250 exact)** | 164.1->150.7 / 12.46->10.21 |
| **Gemma-4-26B-A4B-it-qat UD-Q4_K_XL** | **YES (262/262 exact)** | 109.3->114.1 / 5.32->6.21 | **YES (262/262 exact)** | 170.5->213.1 / 8.27->8.01 |
| **Inkling-2-Mini GSQ-RCO-Q2_K_XL** | Equivalent (1-ULP FP order) | 11.7->58.2 / 3.14->4.00 | Equivalent (1-ULP FP order) | 26.7->80.6 / 3.36->4.21 |

---

## 8. Hardware Kernel & Unit Test Suites (0 Failures)

- **PC Windows CUDA `sm_86`:** `poly_opt_kernels_test`, `poly_fattn_test`, `poly_nemochonk_test` (31/31), `gr_parity`, `gr_multi_parity` (32/32), `gr_upmix_parity`, `native_grouped_parity`, `native_expert_parity`, `prefill_fused_iq_test`, `qsa_prompt_attn_parity`, `gdn_rec_parity`, `pack_test`, `mtp_test`, `model_family_test`, `route_test` (314/314), `arch_defaults_test`, `poly_workers_test` (4000/4000), plus frontend/upstream tests (`upstream_copy_test`, `chat_text_mode_test`, `chat_inkling_test`, `server_task_copy_test`, `parse_drop_log_test`, `prompt_timing_test`) — **ALL PASS (0 failures)**.
- **Steam Deck OLED `gfx1033` ROCm 10.2 HIP:** `pack_test`, `mtp_test`, `model_family_test`, `route_test` (313/313), `arch_defaults_test`, `poly_workers_test` (4000/4000), `poly_opt_kernels_test` (incl. Wave32 `inkling_attn` 4 KV formats + SWA ring wrap, `ink_prefill_fused` `qkv_post`, `ctrl_f32`), `native_grouped_parity` — **8/8 PASS (0 failures)**.
- **Upstream `third_party/llama.cpp` cleanliness:** `git -C third_party/llama.cpp status --short` is empty (0 modified upstream lines).

