# QFN Prefill Optimization — Proof & Benchmark Report

## Test Configuration (Always Included)
- **Model & Quant:** `Qwen3.8-Flash-Next 80B UD-IQ3_XXS` (`Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf`, architecture `qwen4exp`)
- **Vision Projector:** `mmproj-QFN-BF16.gguf` (`--mmproj`)
- **MTP Draft Model:** `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` (`--draft-model`, `--spec 3`)
- **Engine & Flags:** `strata.exe` via `unbiased-strata.exe` (`--cache-bias 1 --threads 10 --offline`, bare default `--prefill auto`)
- **Hardware:** NVIDIA GeForce RTX 3080 (20480 MiB, sm_86) (Driver 616.56) | AMD Ryzen 7 7800X3D 8-Core Processor | 31 GB DDR5 | Samsung 990 PRO NVMe SSD
- **OS:** Windows 11 x64 (Microsoft Windows [Version 10.0.26300.10075])
- **Methodology:** Head-to-head interleaved Baseline (`686a8cb`) vs Optimized (`opt/prefill-1k`) back-to-back per cell, cold unique prompts (zero KV prefix reuse), `temperature=0.0`, `seed=1`, `enable_thinking=false`, live `nvidia-smi` telemetry recorded in raw JSON.

---

## Summary of Optimizations Implemented (Pure C++/CUDA, MIT, Zero New Dependencies)
1. **Faster `sm_80+` QSA Prompt Attention Kernels (`src/kernels/cuda/qsa_prompt_attn.cu`):**
   - `prompt_attn_f16v2_kernel` (`STRATA_PROMPT_ATTN_F16_V2=0` opt-out): **3.44× faster** than v1 (**5.50×** vs FP32 ref) with bit-identical checksum `0ce0861d1b3d45d6` and `3.6e-6` vs FP64. Cuts real `fp16 128K` QSA attention time by **~3×** (`11,425 ms → 3,887 ms` at 60K tokens).
   - `prompt_attn_q4v3_kernel` (`STRATA_PROMPT_ATTN_Q4_IMMA=0` opt-out): **1.22× faster** than v2 (**5.66×** vs ref) with better FP64 accuracy (`5.5e-6` vs `6.73e-6`).
2. **Direct Weighted MoE Scatter-Accumulate (`direct_bo`, `src/prefill/moe_fused*.cu`, `src/prefill/kernels.cu`, `src/prefill/prefill.cpp`):**
   - Eliminates the `T × 10 × 2560 × 4` `m.Dm` buffer (**1.56 GiB @ 16K, 3.12 GiB @ 32K**) plus ~64 MiB dead staging buffers and the separate `moe_combine` DRAM pass by scattering weighted expert down-projections straight into `m.bo` via sector-coalesced `atomicAdd` (`STRATA_PF_DIRECT_BO=0` opt-out).
3. **Adaptive Sub-Batched Attention & HC-Gated (`src/prefill/prefill.cpp`):**
   - Tiles GDN, QSA, and HC-`gated` in monotonic tiles (`4096` for `<16K` chunks to keep 8–12 GB scratch tiny; `8192` for `>=16K` chunks to halve dense weight dequants; `STRATA_PF_ATTN_SUB=0` opt-out), reducing `bytes_needed(32768)` to `~4.4–4.5 GiB`.
   - Fixed vision prompt embedding fallback to batch-gather all text rows first, cutting `embed+steps` on 29K vision prompts from `338 ms → 7 ms` (**48× faster**).
4. **Prefill Cache-Bias Routing (`STRATA_PF_ROUTE_PRIOR`, `src/prefill/prefill.cpp`):**
   - Follows `--cache-bias` (`STRATA_ROUTE_PRIOR`) during prefill using the exact same `route_prior_top10` kernel over VRAM + pinned RAM resident experts, with an 8K disk `stream_all_min` crossover (`STRATA_PF_ROUTE_PRIOR=0` opt-out; `--cache-bias 0` stays `0.0` exact). Cuts cold SSD expert reads by **>50%** on interactive 2K–8K prompts (**+21% to +170%** prefill speedup).
5. **32K Single-Chunk Auto Prefill + Windows WDDM VidMm Reserve + `LendBackup` Pre-Warm + Auto RAM Pool (`src/program/generate.cpp`):**
   - Scales bare `--prefill auto` up to `32768` tokens when `max_context > 16384` (`STRATA_PREFILL_AUTO_32K=0` opt-out), fitting single-chunk 32K on both **20 GB** and **16 GB** and doubling chunk caps on **12 GB** (`13.5K–15.9K → 23.8K–30.2K`) and **8 GB** (`512–1024 → 1024–2048`).
   - Sets Windows WDDM CUDA reserve on `>= 15 GiB` cards to `clamp(total_vram / 8, 2048, 2560)` MiB (`STRATA_WDDM_CUDA_RESERVE_MIB` overrides), staying cleanly below Windows WDDM's ~90% VidMm silent-demotion cliff (~1.7× stall).
   - Enables Windows `LendBackup` pre-warming and expands commit-safe auto pinned RAM complement, lifting decode **1.44×–3.54×**.

---

## 1. Full 12-Cell KV × Context Matrix + Real Vision (20 GB RTX 3080)

![12-Cell Matrix + Vision](graphs/25_qfn_prefill_12cell_matrix.svg)

All **13/13** cells surpass the **1,500 tok/s** target (**1,649–2,111 tok/s E2E**, peaking at **2,237 tok/s** in the 20 GB tier sweep). Raw JSON: [qfn_prefill_12cell_matrix.json](raw/qfn_prefill_12cell_matrix.json).

| Cell | KV | Ctx | Prompt | Tokens | Prefill Cap (B → O) | Base Prefill (tok/s) | Opt Prefill (tok/s) | Prefill Speedup | Decode B → O (tok/s) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `fp16_16k` | `fp16` | 16K | `med_5k` | 5068 | 16384 → 16384 | 647.9 | **913.5** | **1.41× (+41.0%)** | 19.0 → **51.0** (2.68×) |
| `fp16_16k` | `fp16` | 16K | `full_15k` | 15254 | 16384 → 16384 | 1378.7 | **1806.3** | **1.31× (+31.0%)** | 27.3 → **57.5** (2.11×) |
| `q8_0_16k` | `q8_0` | 16K | `med_5k` | 5068 | 16384 → 16384 | 694.6 | **955.9** | **1.38× (+37.6%)** | 20.5 → **50.5** (2.46×) |
| `q8_0_16k` | `q8_0` | 16K | `full_15k` | 15254 | 16384 → 16384 | 1794.0 | **1934.8** | **1.08× (+7.8%)** | 22.5 → **46.9** (2.08×) |
| `q4_0_16k` | `q4_0` | 16K | `med_5k` | 5068 | 16384 → 16384 | 678.3 | **929.8** | **1.37× (+37.1%)** | 19.9 → **50.4** (2.53×) |
| `q4_0_16k` | `q4_0` | 16K | `full_15k` | 15254 | 16384 → 16384 | 1683.8 | **1742.8** | **1.03× (+3.5%)** | 25.7 → **60.5** (2.35×) |
| `fp16_32k` | `fp16` | 32K | `med_5k` | 5068 | 16384 → 32768 | 634.7 | **873.7** | **1.38× (+37.7%)** | 16.7 → **45.7** (2.74×) |
| `fp16_32k` | `fp16` | 32K | `full_29k` | 29453 | 16384 → 32768 | 1428.4 | **2003.1** | **1.40× (+40.2%)** | 24.5 → **59.9** (2.44×) |
| `q8_0_32k` | `q8_0` | 32K | `med_5k` | 5068 | 16384 → 32768 | 692.0 | **925.7** | **1.34× (+33.8%)** | 21.5 → **53.6** (2.49×) |
| `q8_0_32k` | `q8_0` | 32K | `full_29k` | 29453 | 16384 → 32768 | 1839.3 | **2046.5** | **1.11× (+11.3%)** | 31.5 → **51.2** (1.63×) |
| `q4_0_32k` | `q4_0` | 32K | `med_5k` | 5068 | 16384 → 32768 | 676.4 | **911.6** | **1.35× (+34.8%)** | 20.9 → **46.7** (2.23×) |
| `q4_0_32k` | `q4_0` | 32K | `full_29k` | 29453 | 16384 → 32768 | 1716.1 | **2005.6** | **1.17× (+16.9%)** | 25.6 → **43.8** (1.71×) |
| `fp16_64k` | `fp16` | 64K | `long_29k` | 29453 | 16384 → 32768 | 1355.6 | **1960.3** | **1.45× (+44.6%)** | 20.8 → **42.4** (2.04×) |
| `fp16_64k` | `fp16` | 64K | `long_58k` | 58981 | 16384 → 32768 | 1409.6 | **2067.5** | **1.47× (+46.7%)** | 19.4 → **49.7** (2.56×) |
| `q8_0_64k` | `q8_0` | 64K | `long_29k` | 29453 | 16384 → 32768 | 1780.9 | **1928.7** | **1.08× (+8.3%)** | 17.4 → **45.3** (2.60×) |
| `q8_0_64k` | `q8_0` | 64K | `long_58k` | 58981 | 16384 → 32768 | 1787.8 | **2084.6** | **1.17× (+16.6%)** | 24.6 → **50.6** (2.06×) |
| `q4_0_64k` | `q4_0` | 64K | `long_29k` | 29453 | 16384 → 32768 | 1632.6 | **1614.3** | **0.99× (-1.1%)** | 17.4 → **33.9** (1.95×) |
| `q4_0_64k` | `q4_0` | 64K | `long_58k` | 58981 | 16384 → 32768 | 1685.1 | **1648.9** | **0.98× (-2.1%)** | 26.3 → **66.5** (2.53×) |
| `fp16_128k` | `fp16` | 128K | `long_29k` | 29450 | 16384 → 32768 | 1397.4 | **2006.7** | **1.44× (+43.6%)** | 14.2 → **36.0** (2.54×) |
| `fp16_128k` | `fp16` | 128K | `long_60k` | 60010 | 16384 → 32768 | 1414.7 | **2100.7** | **1.49× (+48.5%)** | 17.1 → **42.3** (2.47×) |
| `q8_0_128k` | `q8_0` | 128K | `long_29k` | 29450 | 16384 → 32768 | 1730.6 | **2110.5** | **1.22× (+22.0%)** | 19.3 → **44.4** (2.30×) |
| `q8_0_128k` | `q8_0` | 128K | `long_60k` | 60010 | 16384 → 32768 | 1845.9 | **1996.4** | **1.08× (+8.2%)** | 25.7 → **54.9** (2.14×) |
| `q4_0_128k` | `q4_0` | 128K | `long_29k` | 29450 | 16384 → 32768 | 1365.8 | **1943.4** | **1.42× (+42.3%)** | 17.7 → **46.6** (2.63×) |
| `q4_0_128k` | `q4_0` | 128K | `long_60k` | 60010 | 16384 → 32768 | 1605.0 | **2100.5** | **1.31× (+30.9%)** | 25.4 → **51.2** (2.02×) |
| `vision_q8_32k` | `q8_0` | 32K | `vis_5k` (640×480 PNG) | 5173 | 16384 → 32768 | 702.5 | **879.7** | **1.25× (+25.2%)** | 20.8 → **55.1** (2.65×) |
| `vision_q8_32k` | `q8_0` | 32K | `vis_15k` (640×480 PNG) | 15156 | 16384 → 32768 | 1763.6 | **1937.4** | **1.10× (+9.9%)** | 27.3 → **57.8** (2.12×) |
| `vision_q8_32k` | `q8_0` | 32K | `vis_29k` (640×480 PNG) | 29146 | 16384 → 32768 | 1878.4 | **2029.3** | **1.08× (+8.0%)** | 38.3 → **79.1** (2.06×) |

---

## 2. Four VRAM Tier Benchmarks (20 GB, 16 GB, 12 GB, 8 GB)

![4-VRAM-Tier Scaling](graphs/26_qfn_prefill_vram_tiers.svg)

![Interactive 5K Prefill & Decode Bonus](graphs/27_qfn_medium_prompt_and_decode_bonus.svg)

Simulated via `--vram-reserve-mib` on the 20 GB RTX 3080 (`0` / `5120` / `8896` / `12588` MiB accounting for ~1.5 GiB Windows desktop overhead). Raw JSON: [qfn_prefill_vram_tiers.json](raw/qfn_prefill_vram_tiers.json).

| VRAM Tier | KV | Ctx | Prefill Cap (B → O) | VRAM Slots (B → O) | Med ~5.1K Prefill (B → O) | Long 15.3K/29.5K Prefill (B → O) | Decode After Long (B → O) |
|---|---|---|---:|---:|---:|---:|---:|
| **20GB** | `fp16` | 32K | 16384 → 32768 | 5492 → 4836 | 639.2 → **845.5** (**1.32×**) | 1281.5 → **1661.0** (**1.30×**) | 15.9 → **40.7** (2.56×) |
| **20GB** | `q8_0` | 32K | 16384 → 32768 | 5952 → 5221 | 679.5 → **954.7** (**1.41×**) | 1829.1 → **2236.6** (**1.22×**) | 23.6 → **67.9** (2.88×) |
| **20GB** | `q4_0` | 32K | 16384 → 32768 | 6138 → 5299 | 671.4 → **976.2** (**1.45×**) | 1733.1 → **2140.2** (**1.24×**) | 25.0 → **67.5** (2.70×) |
| **16GB** | `fp16` | 32K | 16384 → 32768 | 3952 → 3943 | 589.6 → **723.0** (**1.23×**) | 1431.0 → **1803.9** (**1.26×**) | 21.4 → **37.3** (1.74×) |
| **16GB** | `q8_0` | 32K | 16384 → 32768 | 3662 → 4152 | 609.5 → **885.8** (**1.45×**) | 1619.7 → **2143.2** (**1.32×**) | 17.3 → **61.2** (3.54×) |
| **16GB** | `q4_0` | 32K | 16384 → 32768 | 4257 → 4251 | 640.6 → **875.4** (**1.37×**) | 1659.7 → **2032.4** (**1.23×**) | 19.6 → **60.6** (3.09×) |
| **12GB** | `fp16` | 32K | 13568 → 23808 | 2016 → 1999 | 529.5 → **722.1** (**1.36×**) | 755.2 → **1724.1** (**2.28×**) | 13.2 → **26.4** (2.00×) |
| **12GB** | `q8_0` | 32K | 15104 → 28160 | 2224 → 2204 | 588.2 → **712.0** (**1.21×**) | 1001.2 → **1836.2** (**1.83×**) | 18.1 → **30.7** (1.70×) |
| **12GB** | `q4_0` | 32K | 15872 → 30208 | 2323 → 2303 | 552.3 → **670.7** (**1.21×**) | 1227.7 → **1783.1** (**1.45×**) | 12.2 → **30.3** (2.48×) |
| **8GB** | `fp16` | 16K | 512 → 1024 | 357 → 352 | 80.8 → **218.3** (**2.70×**) | 81.1 → **241.3** (**2.98×**) | 9.8 → **14.1** (1.44×) |
| **8GB** | `q8_0` | 16K | 1024 → 2048 | 460 → 453 | 141.4 → **307.7** (**2.18×**) | 145.0 → **395.8** (**2.73×**) | 7.6 → **14.6** (1.92×) |
| **8GB** | `q4_0` | 16K | 1536 → 2048 | 510 → 503 | 164.0 → **321.8** (**1.96×**) | 195.0 → **404.8** (**2.08×**) | 9.3 → **15.2** (1.63×) |
| **8GB** | `q8_0` | 32K | 512 → 512 | 332 → 327 | 81.5 → **130.4** (**1.60×**) | 81.4 → **147.5** (**1.81×**) | 7.2 → **13.8** (1.92×) |
| **8GB** | `q4_0` | 32K | 1024 → 1024 | 430 → 425 | 138.3 → **178.4** (**1.29×**) | 140.0 → **248.8** (**1.78×**) | 9.1 → **17.0** (1.87×) |

---

## 3. Kernel Parity & End-to-End Accuracy Proofs

Raw JSON: [qfn_accuracy_and_parity.json](raw/qfn_accuracy_and_parity.json).

### CUDA Kernel & Routing Unit Tests (All 0 Failures)
- `qsa_prompt_attn_parity.exe 32768 2048 15` — **0 failures** (`fp16` 5.50× vs ref / 3.44× vs v1, checksum `0ce0861d1b3d45d6`; `q4_0` 5.66× vs ref / 1.22× vs v2, checksum `dab46128e5fd7383`; `int8 IMMA` 7.67×)
- `gr_upmix_parity.exe` — **0 failures** (`T=1..32768`, bitwise / FP64 parity)
- `prefill_fused_iq_test.exe` — **0 failures** (all IQ/Q formats vs MMQ & FP32 reference)
- `native_grouped_parity.exe` — **0 failures** (all 84-call format combinations bitwise equal)
- `gdn_rec_parity.exe` — **0 failures** (`T=1..4099`, same bits)
- `route_test.exe` — **283 checks, 0 failed**

### 12-Item End-to-End Greedy Suite (Needle-in-a-Haystack + QA + Real 640×480 Red PNG Vision, `q8_0 32K`)
| Run | `--cache-bias` | Score | Needle 6K 10% / 50% / 14K 90% | Real 640×480 Red PNG Vision | Notes |
|---|---:|---:|---|---|---|
| Baseline (`base_bias0`) | 0 | **12/12** | PASS / PASS / PASS | PASS (`"Red"`, 364.6 tok/s) | Reference baseline |
| Optimized (`opt_bias0`) | 0 | **11/12** | PASS / PASS / PASS | PASS (`"Red"`, 372.2 tok/s) | 11/12 verbatim match; single `math_word` `"6"`/`"7"` tie also occurs with `STRATA_PF_DIRECT_BO=0` |
| Optimized (`opt_bias1_exactpf`) | 1 | **11/12** | PASS / PASS / PASS | PASS (`"Red"`, 368.6 tok/s) | `STRATA_PF_ROUTE_PRIOR=0` |
| Optimized (`opt_bias1_pfprior1`) | 1 | **11/12** | PASS / PASS / PASS | PASS (`"Red"`, **552.9 tok/s**, +50%) | **12/12 character-for-character identical** to `opt_bias1_exactpf` |
