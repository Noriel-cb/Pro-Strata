# Cross-Model Prefill & Decode Report — PC (RTX 3080) & Steam Deck (HIP `gfx1033`)

## Hardware & OS Metadata (Always Included)
- **PC:** NVIDIA GeForce RTX 3080 20 GB (`sm_86`, WDDM Driver `616.56`), AMD Ryzen 7 7800X3D, 32 GB DDR5 RAM, Samsung 990 PRO NVMe SSD | **OS:** Windows 11 x64 (`Version 10.0.26300.10075`)
- **Steam Deck:** Steam Deck OLED / Van Gogh APU (AMD Custom APU 0405, Radeon RDNA2 gfx1033, 16 GB LPDDR5 shared memory, NVMe SSD) | **OS:** Linux 7.2.7-valve2-2-neptune-72-g31504582a073 (SteamOS) | ROCm 10.2 HIP (`AMD_OPT_FLUSH=0`, `HSA_ENABLE_SDMA=0`)

## Models & Quants Tested
| Model Family | PC GGUF + Vision / Draft | Steam Deck GGUF + Vision / Draft | Engine |
|---|---|---|---|
| **Qwen4-35B-A3B** | `Qwen4-35B-A3B-UD-Q4_K_XL` & `UD-Q8_K_XL` + `mmproj-Qwen4-35B-BF16.gguf` + embedded `blk.40.*` MTP | `Qwen4-35B-A3B-UD-IQ3_XXS` & `UD-IQ4_XS` + `mmproj-Qwen4-35B-BF16.gguf` + embedded `blk.40.*` MTP | `strata` |
| **Qwen3.8-Flash-Next 80B (QFN)** | `Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf` + `mmproj-QFN-BF16.gguf` + `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` | Same | `strata` |
| **Qwen 3.6 35B-A3B** | `Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf` | Same | `strata-poly` |
| **Gemma 4 26B-A4B** | `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` + `Gemma26b-mmproj-BF16.gguf` + `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` | `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` + `mtp-gemma-4-26B-A4B-it-qat-Q4_0.gguf` | `strata-poly` |
| **Inkling 2 Mini (UD)** | `Inkling-2-Mini-UD-Q4_K_XL.gguf` + `mmproj-ink2-mini-BF16.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf` | `Inkling-2-Mini-UD-Q3_K_XL.gguf` + `mmproj-ink2-mini-BF16.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf` | `strata-poly` |
| **Inkling 2 Mini (GSQ-RCO)** | `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` + `mmproj--GSQ-Inkling-2-Mini-BF16.gguf` + `dspark-GSQ-Inkling-2-Mini-Q8_0.gguf` | `Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf` + `mmproj-GSQ-Inkling-2-Mini-BF16.gguf` + `dspark-GSQ-Inkling-2-Mini-Q8_0.gguf` | `strata-poly` |

---

## 1. PC Cross-Model Overview (20 / 16 / 12 / 8 GB VRAM Tiers)

![PC All 5 Models x 4 VRAM Tiers](graphs/28_pc_all_models_vram_tiers.svg)

### Windows WDDM VidMm Guard Fix in `strata-poly.exe` (`src/poly/engine.cpp`)
Without a WDDM reserve floor, `strata-poly` kept only `640 → 320 MiB` free on a 20 GB Windows GPU (`vram_free_mib = 214–482 MiB`), pushing heavy models like `Inkling-2-Mini UD-Q4_K_XL` to `20,000–20,120 MiB` VRAM and triggering severe Windows WDDM paging collapses (`142–905 tok/s` prefill, `7.6–27 tok/s` decode). Adding the `clamp(total_vram / 8, 2048, 2560)` MiB Windows WDDM guard (overridable via PROMPIT's `VRAM RESERVE` / `--vram-reserve-mib N`) fixed the collapse with **100% (12/12) exact reply match** and zero expert-slot loss on models that fit in VRAM:

| Cell | Model & Quant | Prompt | Prefill B → O (tok/s) | Decode B → O (tok/s) | Free VRAM (B → O) | Reply Parity |
|---|---|---|---:|---:|---:|---|
| `inkling_20GB_q8_32k` | `Inkling-2-Mini UD-Q4_K_XL` | `med_5k` (5645) | 905.2 → **1230.1** (**1.36×**) | 21.1 → **43.7** | 456 → **1848 MiB** | EXACT |
| `inkling_20GB_q8_32k` | `Inkling-2-Mini UD-Q4_K_XL` | `long_28k` (32204) | 1357.1 → **1344.4** (**0.99×**) | 45.9 → **49.7** | 456 → **1848 MiB** | EXACT |
| `inkling_20GB_q4_32k` | `Inkling-2-Mini UD-Q4_K_XL` | `med_5k` (5645) | 754.6 → **1333.3** (**1.77×**) | 27.3 → **33.9** | 214 → **1760 MiB** | EXACT |
| `inkling_20GB_q4_32k` | `Inkling-2-Mini UD-Q4_K_XL` | `long_28k` (32204) | 1466.6 → **1391.6** (**0.95×**) | 46.8 → **46.5** | 214 → **1760 MiB** | EXACT |
| `inkling_20GB_q8_64k` | `Inkling-2-Mini UD-Q4_K_XL` | `med_5k` (5645) | 1584.7 → **1427.6** (**0.90×**) | 52.4 → **48.1** | 482 → **2019 MiB** | EXACT |
| `inkling_20GB_q8_64k` | `Inkling-2-Mini UD-Q4_K_XL` | `long_48k` (56189) | 1366.3 → **1217.3** (**0.89×**) | 40.1 → **37.2** | 482 → **2019 MiB** | EXACT |
| `inkling_20GB_q8_128k` | `Inkling-2-Mini UD-Q4_K_XL` | `med_5k` (5645) | 1460.3 → **1518.7** (**1.04×**) | 48.2 → **47.5** | 386 → **1884 MiB** | EXACT |
| `inkling_20GB_q8_128k` | `Inkling-2-Mini UD-Q4_K_XL` | `long_58k` (67889) | 1254.7 → **1314.0** (**1.05×**) | 34.9 → **39.1** | 386 → **1884 MiB** | EXACT |
| `inkling_gsq_20GB_fp16_128k` | `Inkling-2-Mini GSQ-RCO-IQ3_S` | `long_28k` (32204) | 1795.7 → **1817.7** (**1.01×**) | 57.6 → **57.7** | 2203 → **6667 MiB** | EXACT |
| `qwen36_20GB_fp16_128k` | `Qwen3.6-35B-A3B UD-IQ3_XXS` | `long_28k` (28323) | 3786.6 → **3765.5** (**0.99×**) | 182.1 → **183.0** | 1767 → **4323 MiB** | EXACT |
| `gemma4_20GB_int8_128k` | `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | `long_58k` (62602) | 2403.3 → **2042.4** (**0.85×**) | 121.5 → **89.7** | 2295 → **3397 MiB** | EXACT |
| `inkling_parity_bias0` | `Inkling-2-Mini UD-Q4_K_XL` | `par_5k` (5645) | 884.5 → **1157.3** (**1.31×**) | 19.7 → **33.9** | 463 → **1641 MiB** | EXACT |

### Full PC Cross-Model Survey (Qwen4-35B, QFN 80B, Qwen 3.6, Gemma 4, Inkling Q4_K_XL, Inkling GSQ-RCO-IQ3_S)
Raw JSON: [qwen4_pc_vram_tiers.json](raw/qwen4_pc_vram_tiers.json), [qwen4_pc_matrix.json](raw/qwen4_pc_matrix.json), [poly_pc_all_models.json](raw/poly_pc_all_models.json) & [poly_pc_wddm_ab.json](raw/poly_pc_wddm_ab.json). *(Note: Qwen4 full 12-cell & parity report lives in [qwen4-35b-support.md](qwen4-35b-support.md); QFN 12-cell & 4-tier tables live in [qfn-prefill-opt.md](qfn-prefill-opt.md).)*

| Model & Quant | Tier | KV | Ctx | Med Prompt (~5K) | Long Prompt | Decode | Peak VRAM |
|---|---|---|---|---:|---:|---:|---:|
| `Qwen4-35B-A3B UD-Q4_K_XL` *(Vision+MTP, `strata`)* | **20GB** | `q8_0` | 32K | 2856.9 tok/s (5119 tok) | **3691.4 tok/s** (30482 tok) | **129.0 tok/s** | 17746 MiB |
| `Qwen4-35B-A3B UD-Q4_K_XL` *(Vision+MTP, `strata`)* | **16GB** | `q8_0` | 32K | 2310.0 tok/s (5119 tok) | **3370.5 tok/s** (30482 tok) | 79.4 tok/s *(5K: 110.0)* | 16068 MiB |
| `Qwen4-35B-A3B UD-Q4_K_XL` *(Vision+MTP, `strata`)* | **12GB** | `q8_0` | 32K | 2244.4 tok/s (5119 tok) | **2337.5 tok/s** (15605 tok) | **102.2 tok/s** | 12507 MiB |
| `Qwen4-35B-A3B UD-Q4_K_XL` *(Vision+MTP, `strata`)* | **8GB** | `q8_0` | 16K | 2183.8 tok/s (5119 tok) | **2841.0 tok/s** (15605 tok) | **99.2 tok/s** | 8534 MiB |
| `Qwen4-35B-A3B UD-Q8_K_XL` *(Vision+MTP, `strata`)* | **20GB** | `q8_0` | 32K | 2195.2 tok/s (5179 tok) | **3026.4 tok/s** (31186 tok) | **78.5 tok/s** | 17849 MiB |
| `Qwen4-35B-A3B UD-Q8_K_XL` *(Vision+MTP, `strata`)* | **16GB** | `q8_0` | 32K | 1810.7 tok/s (5119 tok) | **3020.0 tok/s** (30482 tok) | 61.2 tok/s | 15077 MiB |
| `Qwen4-35B-A3B UD-Q8_K_XL` *(Vision+MTP, `strata`)* | **12GB** | `q8_0` | 32K | 1650.9 tok/s (5119 tok) | **2765.7 tok/s** (15605 tok) | 53.0 tok/s | 12422 MiB |
| `Qwen4-35B-A3B UD-Q8_K_XL` *(Vision+MTP, `strata`)* | **8GB** | `q8_0` | 16K | 1644.4 tok/s (5119 tok) | **2290.9 tok/s** (15605 tok) | 33.7 tok/s | 8894 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **20GB** | `fp16` | 32K | 3207.7 tok/s (4965 tok) | 2985.6 tok/s (28321 tok) | 169.0 tok/s | 17119 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **20GB** | `q8_0` | 32K | 3712.2 tok/s (4965 tok) | 3612.0 tok/s (28321 tok) | 192.0 tok/s | 16563 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **20GB** | `q4_0` | 32K | 3777.7 tok/s (4965 tok) | 3553.6 tok/s (28321 tok) | 113.4 tok/s | 16391 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **20GB** | `q8_0` | 16K | 3786.8 tok/s (4964 tok) | 3594.5 tok/s (14636 tok) | 161.2 tok/s | 16600 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **20GB** | `q8_0` | 64K | 3779.1 tok/s (4963 tok) | 3172.3 tok/s (49414 tok) | 197.3 tok/s | 16875 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **20GB** | `q8_0` | 128K | 3398.1 tok/s (4964 tok) | 3044.6 tok/s (59700 tok) | 170.9 tok/s | 18028 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **20GB** | `fp16` | 128K | 3866.0 tok/s (28319 tok) | — | 182.6 tok/s | 18822 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **16GB** | `q8_0` | 32K | 3901.6 tok/s (4966 tok) | 3822.8 tok/s (28319 tok) | 160.2 tok/s | 16273 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **12GB** | `q8_0` | 32K | 2107.3 tok/s (4966 tok) | 2119.7 tok/s (14945 tok) | 119.4 tok/s | 12961 MiB |
| `Qwen3.6-35B-A3B UD-IQ3_XXS` | **8GB** | `q8_0` | 16K | 2212.3 tok/s (4966 tok) | 2561.2 tok/s (14636 tok) | 103.6 tok/s | 9633 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **20GB** | `fp16` | 32K | 3669.1 tok/s (5206 tok) | 2846.9 tok/s (29697 tok) | 122.2 tok/s | 17660 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **20GB** | `int8` | 32K | 3422.8 tok/s (5206 tok) | 3080.6 tok/s (29697 tok) | 142.9 tok/s | 17116 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **20GB** | `int8` | 16K | 3572.3 tok/s (5205 tok) | 3759.9 tok/s (15347 tok) | 156.4 tok/s | 16922 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **20GB** | `int8` | 64K | 3313.1 tok/s (5204 tok) | 2724.9 tok/s (51815 tok) | 106.3 tok/s | 17456 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **20GB** | `int8` | 128K | 2882.9 tok/s (5205 tok) | 2231.0 tok/s (62601 tok) | 151.8 tok/s | 18270 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **20GB** | `fp16` | 128K | 2649.8 tok/s (29695 tok) | — | 131.0 tok/s | 17737 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **16GB** | `int8` | 32K | 2868.3 tok/s (5207 tok) | 2596.6 tok/s (29695 tok) | 95.3 tok/s | 16233 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **12GB** | `int8` | 32K | 2064.4 tok/s (5207 tok) | 1882.4 tok/s (15671 tok) | 121.5 tok/s | 12751 MiB |
| `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL` | **8GB** | `int8` | 16K | 2574.4 tok/s (5207 tok) | 3027.8 tok/s (15347 tok) | 89.5 tok/s | 8993 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **20GB** | `fp16` | 32K | 1276.2 tok/s (5645 tok) | 1283.9 tok/s (32204 tok) | 49.8 tok/s | 20082 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **20GB** | `q8_0` | 32K | 142.8 tok/s (5645 tok) | 1441.3 tok/s (32204 tok) | 54.3 tok/s | 20010 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **20GB** | `q4_0` | 32K | 272.7 tok/s (5645 tok) | 1511.1 tok/s (32204 tok) | 47.5 tok/s | 20029 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **20GB** | `q8_0` | 16K | 1513.9 tok/s (5645 tok) | — | 55.0 tok/s | 19896 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **20GB** | `q8_0` | 64K | 203.5 tok/s (5645 tok) | 1202.4 tok/s (56189 tok) | 25.5 tok/s | 20120 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **20GB** | `q8_0` | 128K | 1539.9 tok/s (5645 tok) | 1068.9 tok/s (67889 tok) | 31.7 tok/s | 20088 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **20GB** | `fp16` | 128K | 1098.6 tok/s (32204 tok) | — | 36.8 tok/s | 20067 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **16GB** | `q8_0` | 32K | 1062.3 tok/s (5645 tok) | 1082.2 tok/s (32204 tok) | 41.3 tok/s | 16479 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **12GB** | `q8_0` | 32K | 832.8 tok/s (5645 tok) | 848.8 tok/s (16994 tok) | 47.8 tok/s | 13510 MiB |
| `Inkling-2-Mini UD-Q4_K_XL` | **8GB** | `q8_0` | 16K | 606.7 tok/s (5645 tok) | — | 23.9 tok/s | 9646 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **20GB** | `fp16` | 32K | 1726.9 tok/s (5645 tok) | 1814.2 tok/s (32204 tok) | 68.1 tok/s | 15646 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **20GB** | `q8_0` | 32K | 1942.8 tok/s (5645 tok) | 1852.0 tok/s (32204 tok) | 58.1 tok/s | 15042 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **20GB** | `q4_0` | 32K | 2056.5 tok/s (5645 tok) | 1838.9 tok/s (32204 tok) | 58.0 tok/s | 14844 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **20GB** | `q8_0` | 16K | 2059.2 tok/s (5645 tok) | 1946.1 tok/s (14654 tok) | 70.9 tok/s | 14704 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **20GB** | `q8_0` | 64K | 2037.6 tok/s (5645 tok) | 1682.7 tok/s (56189 tok) | 50.7 tok/s | 15727 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **20GB** | `q8_0` | 128K | 1798.6 tok/s (5645 tok) | 1417.3 tok/s (67889 tok) | 41.3 tok/s | 17815 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **20GB** | `fp16` | 128K | 1616.6 tok/s (32204 tok) | — | 51.6 tok/s | 19668 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **16GB** | `q8_0` | 32K | 2047.0 tok/s (5645 tok) | 1775.3 tok/s (32204 tok) | 44.2 tok/s | 15397 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **12GB** | `q8_0` | 32K | 1593.8 tok/s (5645 tok) | 1648.1 tok/s (16994 tok) | 43.8 tok/s | 12997 MiB |
| `Inkling-2-Mini GSQ-RCO-IQ3_S` | **8GB** | `q8_0` | 16K | 1257.7 tok/s (5645 tok) | 1238.5 tok/s (14654 tok) | 56.0 tok/s | 9448 MiB |

---

## 2. Steam Deck (`gfx1033` HIP, SteamOS) — All 5 Models

![Steam Deck All 5 Models](graphs/29_steam_deck_all_models.svg)

- **Unit & GPU Kernel Suites on Deck (12/12 PASS, 0 failures):** `pack_test`, `mtp_test`, `model_family_test`, `route_test` (290/290), `arch_defaults_test`, `ple_reader_test --selftest`, `prompt_timing_test`, `chat_text_mode_test`, `chat_inkling_test`, `parse_drop_log_test`, `server_task_copy_test`, `upstream_copy_test` (plus `poly_opt_kernels_test`, `poly_mmq_tiles_test` 102/102, `primo_kernels_test` 38/38).
- Raw JSON: [qwen4_deck.json](raw/qwen4_deck.json) & [deck_all_models_opt.json](raw/deck_all_models_opt.json).

| Run ID | Model & Quant | Engine | KV | Short (~0.9K–1.0K tok) | Long (~2.8K–3.3K tok) |
|---|---|---|---|---:|---:|
| `qwen4_iq3_q8_cb1` | `Qwen4-35B-A3B UD-IQ3_XXS (Vision+Embedded MTP)` | `strata` | `q8_0` | 905: **99.6** tok/s (tg 13.6) | 2969: **158.5** tok/s (tg 13.6) |
| `qwen4_iq3_q4_cb1` | `Qwen4-35B-A3B UD-IQ3_XXS (Vision+Embedded MTP)` | `strata` | `q4_0` | 905: **94.6** tok/s (tg 15.7) | 2969: **164.3** tok/s (tg **18.0**) |
| `qwen4_iq4_q8_cb1` | `Qwen4-35B-A3B UD-IQ4_XS (Vision+Embedded MTP)` | `strata` | `q8_0` | 905: **89.9** tok/s (tg 11.4) | 2969: **149.9** tok/s (tg 11.2) |
| `qwen4_iq4_q4_cb1` | `Qwen4-35B-A3B UD-IQ4_XS (Vision+Embedded MTP)` | `strata` | `q4_0` | 905: **90.6** tok/s (tg 12.7) | 2969: **153.0** tok/s (tg **14.6**) |
| `qfn_q8_base` | `Qwen3.8-Flash-Next 80B UD-IQ3_XXS (MTP+Vision)` | `strata` | `q8_0` | 891: **22.7** tok/s (tg 1.4) | 2806: **34.2** tok/s (tg 1.9) |
| `qfn_q8_opt` | `Qwen3.8-Flash-Next 80B UD-IQ3_XXS (MTP+Vision)` | `strata` | `q8_0` | 891: **24.5** tok/s (tg 1.9) | 2806: **39.0** tok/s (tg 2.4) |
| `qfn_q4_base` | `Qwen3.8-Flash-Next 80B UD-IQ3_XXS (MTP+Vision)` | `strata` | `q4_0` | 891: **24.5** tok/s (tg 1.8) | 2806: **37.5** tok/s (tg 2.7) |
| `qfn_q4_opt` | `Qwen3.8-Flash-Next 80B UD-IQ3_XXS (MTP+Vision)` | `strata` | `q4_0` | 891: **24.1** tok/s (tg 1.9) | 2806: **37.8** tok/s (tg 2.8) |
| `qfn_fp16_base` | `Qwen3.8-Flash-Next 80B UD-IQ3_XXS (MTP+Vision)` | `strata` | `fp16` | 891: **24.2** tok/s (tg 1.7) | 2806: **37.6** tok/s (tg 2.5) |
| `qfn_fp16_opt` | `Qwen3.8-Flash-Next 80B UD-IQ3_XXS (MTP+Vision)` | `strata` | `fp16` | 891: **24.3** tok/s (tg 1.8) | 2806: **36.8** tok/s (tg 2.6) |
| `q36_q8_opt` | `Qwen3.6-35B-A3B UD-IQ3_XXS` | `strata-poly` | `q8_0` | 891: **88.5** tok/s (tg 14.1) | 2806: **156.9** tok/s (tg 18.9) |
| `q36_q4_opt` | `Qwen3.6-35B-A3B UD-IQ3_XXS` | `strata-poly` | `q4_0` | 891: **93.0** tok/s (tg 12.9) | 2806: **154.7** tok/s (tg 19.3) |
| `gemma4_int8_opt` | `Gemma-4-26B-A4B-it-qat UD-Q4_K_XL (MTP)` | `strata-poly` | `int8` | 940: **112.7** tok/s (tg 10.3) | 2965: **163.5** tok/s (tg 13.2) |
| `ink_q3_q8_opt` | `Inkling-2-Mini UD-Q3_K_XL (DSpark+Vision)` | `strata-poly` | `q8_0` | 1034: **51.0** tok/s (tg 5.7) | 3263: **75.9** tok/s (tg 7.4) |
| `ink_gsq_q8_opt` | `Inkling-2-Mini GSQ-RCO-Q2_K_XL (DSpark+Vision)` | `strata-poly` | `q8_0` | 1034: **24.8** tok/s (tg 5.1) | 3263: **47.3** tok/s (tg 6.1) |
