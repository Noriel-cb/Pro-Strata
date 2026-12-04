# Pro-Strata Release Metrics — Prefill & Decode Performance Guide

**Build**: `main` (`8d414e8`, Windows MSVC 19.44 + CUDA 12.9 `build-opt-win`)  
**Date**: 2026-11-30  
**Test Rig**: NVIDIA RTX 3080 20 GB (`sm_86`, Driver `616.56`), Ryzen 7 7800X3D (12 threads), 32 GB DDR5-4800 (2×16 GB Kingston `KF560C30-16`), Samsung 990 PRO NVMe SSD, Windows 11  
**Uniform Benchmark Settings**: `--cache-bias 1`, **uniform 8-bit KV cache** (`--kv q8_0` / `--kv int8`), native speculative decoding (MTP / DSpark), `temperature=0.0`, `128` output tokens, `enable_thinking=false`, full-context KV reservation (`--kv-whole` on `strata-poly`, default full-context session on `strata`)

> [!IMPORTANT]
> **Why Uniform 8-Bit KV (`q8_0` / `int8`) Instead of `fp16`?**  
> All five models were probed across 32K–256K context and 8–20 GB VRAM before benchmarking. With `fp16` KV:
> - **QFN 80B @ 256K** requires **6.0 GiB** for KV cache alone and fails to fit on **12 GB** (short by `3,597 MiB`) and **8 GB** (short by `7,693 MiB`).
> - **Qwen 3.6** and **Gemma 4 @ 256K** each require **5.0 GiB** for `fp16` KV alone, leaving insufficient room for dense weights on **8 GB** cards.
> - **Gemma 4** supports `fp16`, `int8`, and `int8k` (not `q4_0`), making **8-bit KV** (`q8_0` on Qwen 3.6 / Inkling 2 / QFN [`int8`], `int8` on Gemma 4 — PROMPIT's uniform `KV QUANT = q8_0` setting) the exact highest-precision KV format shared by all five models so every model is measured on identical 8-bit KV precision up to 256K.

---

## 1. Quick-Reference Release Notes Summary (What Speeds to Expect)

Headline throughput ranges across **32K → 256K** allocated context windows (`--cache-bias 1`, uniform 8-bit KV, native MTP/DSpark):

| Model | 20 GB VRAM (Prefill / Decode) | 16 GB VRAM (Prefill / Decode) | 12 GB VRAM (Prefill / Decode) | 8 GB VRAM (Prefill / Decode) |
|---|---|---|---|---|
| **Qwen3.6-35B-A3B UD-IQ3_XXS** *(+ MTP)* | **2,571–2,859** / **178–187 tok/s** | **2,163–2,716** / **90–119 tok/s** | **2,275–2,562** / **103–115 tok/s** | **1,861–2,132** / **53–90 tok/s** |
| **Gemma-4-26B-A4B QAT-UD-Q4_K_XL** *(+ MTP)* | **3,134–3,329** / **138–155 tok/s** | **2,568–3,161** / **85–113 tok/s** | **2,462–2,759** / **98–120 tok/s** | **2,098–2,345** / **54–96 tok/s** |
| **Inkling-2-Mini GSQ-RCO IQ3_S** *(+ DSpark)* | **1,711–2,010** / **56–70 tok/s** | **1,300–1,930** / **49–67 tok/s** | **939–1,523** / **27–44 tok/s** | **837–940** / **15–34 tok/s** *(up to 128K)* |
| **Inkling-2-Mini UD-Q4_K_XL** *(+ DSpark)* | **950–1,564** / **35–54 tok/s** | **837–1,119** / **31–38 tok/s** | **721–869** / **20–42 tok/s** | **696–750** / **15–22 tok/s** *(up to 128K)* |
| **Qwen3.8-Flash-Next 80B UD-IQ3_XXS** *(+ MTP)*\* | **608–661** *(15K: **1,410–1,561**)* / **33–63 tok/s** | **585–624** *(15K: **1,410–1,685**)* / **23–42 tok/s** | **136–588** *(15K: **141–854**)* / **9–26 tok/s** | **134–143** / **6.7–10.5 tok/s** *(32–64K, no MTP)* |

*\*QFN 80B streams cold experts from NVMe in up to 16K-token chunks; fixed streaming overhead amortizes strongly on longer prompts (`~5K` interactive vs `~15K` single-chunk peak shown above, and up to `1,683 tok/s` at 32K filled / `1,347 tok/s` at 241K filled below).*

---

## 2. Minimum VRAM & Context-Window Fit Matrix (Uniform 8-Bit KV, Full Allocation)

Measured strictly against per-tier **Engine VRAM caps** (simulating real Windows GPUs with OS/WDDM desktop headroom: `20 GB ≤ 19.0 GiB`, `16 GB ≤ 15.0 GiB`, `12 GB ≤ 11.0 GiB`, `8 GB ≤ 7.25 GiB` engine VRAM):

| Model | 20 GB (32/64/128/256K) | 16 GB (32/64/128/256K) | 12 GB (32/64/128/256K) | 8 GB (32K / 64K / 128K / 256K) |
|---|---|---|---|---|
| **Qwen3.6-35B-A3B UD-IQ3_XXS** | ✅ All 4 (`100%` VRAM) | ✅ All 4 (`73.5–96.2%`) | ✅ All 4 (`37.0–59.8%`) | ✅ **32K** · ✅ **64K** · ✅ **128K** · ✅ **256K** (`1.4–24.2%`) |
| **Gemma-4-26B-A4B QAT-UD-Q4_K_XL** | ✅ All 4 (`100%` VRAM) | ✅ All 4 (`70.4–89.8%`) | ✅ All 4 (`37.0–56.4%`) | ✅ **32K** · ✅ **64K** · ✅ **128K** · ✅ **256K** (`3.6–23.0%`) |
| **Inkling-2-Mini GSQ-RCO IQ3_S** | ✅ All 4 (`100%` VRAM) | ✅ All 4 (`58.3–100%`) | ✅ All 4 (`13.2–66.0%`) | ✅ **32K** · ✅ **64K** · ✅ **128K** · ❌ **256K** *(needs 8.58 GiB)* |
| **Inkling-2-Mini UD-Q4_K_XL** | ✅ All 4 (`69.4–95.0%`) | ✅ All 4 (`31.6–72.3%`) | ✅ All 4 (`4.4–35.8%`) | ✅ **32K** · ✅ **64K** · ✅ **128K** · ❌ **256K** *(needs 9.01 GiB)* |
| **Qwen3.8-Flash-Next 80B UD-IQ3_XXS (+ MTP)** | ✅ All 4 (`17.0–24.5%`) | ✅ All 4 (`9.2–16.4%`) | ✅ All 4 (`0.7–7.8%`) | ⚠️ **32K & 64K Plain only** *(no MTP, 6.5 GiB)* · ❌ **128K/256K** |

> [!TIP]
> **Elastic KV in Daily Use (PROMPIT Default):**  
> `strata-poly` defaults to **elastic VMM KV** (only committing KV pages as your conversation grows, keeping freed VRAM in the expert cache until needed). On 8 GB cards, Inkling 2 Mini can still launch at 256K with elastic KV for shorter turns, and `strata-poly` users with `--kv-whole` lock the full context window upfront to avoid mid-turn VMM eviction on tight 8 GB cards at 128K–256K.

---

## 3. Benchmark Charts

1. [17_release_vram_scaling.svg](graphs/17_release_vram_scaling.svg) — **VRAM Tier Scaling (20 / 16 / 12 / 8 GB)** at 32K and 256K Context Windows (Prefill & Decode)
2. [18_release_context_window_matrix.svg](graphs/18_release_context_window_matrix.svg) — **Context Window Allocation Curves (32K → 256K)** across all 5 Models & 4 VRAM Tiers
3. [19_release_filled_depth_256k.svg](graphs/19_release_filled_depth_256k.svg) — **Real Filled-Context Depth Scaling (5K → 256K Active Tokens in KV Cache)** on 20 GB VRAM

![VRAM Tier Scaling](graphs/17_release_vram_scaling.svg)

![Context Window Allocation](graphs/18_release_context_window_matrix.svg)

![Filled Context Depth Scaling](graphs/19_release_filled_depth_256k.svg)

---

## 4. Model Specifications & KV Cache Memory Anatomy

| Model | GGUF / Disk Size | Architecture | Engine | Draft / Speculative | Total Experts | 8-Bit KV / Tok | 8-Bit KV (32K / 64K / 128K / 256K) | `fp16` KV @ 256K |
|---|---|---|---|---|---:|---:|---|---:|
| **Qwen3.6-35B-A3B UD-IQ3_XXS** | `Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf` (`13.10 GiB`) | `qwen35moe` (30 GDN + 10 Attn) | `strata-poly` | Built-in MTP | `10,496` | `10,880 B` (`q8_0`) | `0.33 / 0.66 / 1.33 / 2.66 GiB` | `5.00 GiB` |
| **Gemma-4-26B-A4B QAT-UD-Q4_K_XL** | `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` (`13.27 GiB`) | `gemma4` (25 SWA + 5 Full) | `strata-poly` | `mtp-...-Q4_0` (`0.23 GiB`) | `3,840` | `10,240 B` (`int8`) | `0.31 / 0.63 / 1.25 / 2.50 GiB` | `5.00 GiB` |
| **Inkling-2-Mini GSQ-RCO IQ3_S** | `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` (`10.64 GiB`) | `inkling2_loop` (40 SWA + 8 Full) | `strata-poly` | `dspark-GSQ-...-Q8_0` (`0.38 GiB`) | `3,072` | `17,408 B` (`q8_0`) | `0.53 / 1.06 / 2.13 / 4.25 GiB` | `8.00 GiB` |
| **Inkling-2-Mini UD-Q4_K_XL** | `Inkling-2-Mini-UD-Q4_K_XL.gguf` (`16.42 GiB`) | `inkling2_loop` (40 SWA + 8 Full) | `strata-poly` | `dspark-...-Q8_0` (`0.47 GiB`) | `3,072` | `17,408 B` (`q8_0`) | `0.53 / 1.06 / 2.13 / 4.25 GiB` | `8.00 GiB` |
| **Qwen3.8-Flash-Next 80B UD-IQ3_XXS** | `Qwen3.8-Flash-Next-UD-IQ3_XXS` (`77.88 GiB`) | `qwen4exp` (36 GDN + 12 QSA) | `strata` | `mtp-...-Q4_K_M` → Q2_0 (`0.82 GiB`) | `24,576` | `12,672 B` (`int8`) | `0.39 / 0.77 / 1.55 / 3.09 GiB` | `6.00 GiB` |

---

## 5. Filled-Context Depth Scaling (5K → 256K Actual Active Tokens in KV Cache)

While Section 6 measures every allocated context window across all four VRAM tiers on a standardized cold prompt, users also need to know how prefill and decode behave as a live conversation actually fills up to **241K–255K tokens** in the KV cache. Measured on **RTX 3080 20 GB** (`--max-context 262144`, uniform 8-bit KV, `--cache-bias 1`, `128` generated tokens per turn):

| Model | Depth Step | Total Prompt Tokens | Reused + Read | Prefill (tok/s) | Decode (tok/s) | TPOT (ms/tok) | Draft Acc. | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B (UD-Q4_K_XL)** *(v0.1.02)* | **5K** | `4,742` | `0 + 4,742` | **`2152.9`** | **`116.2`** | `8.6` | `91.9%` | `3.31 s` |
|  | **32K** | `28,886` | `4,738 + 24,148` | **`3418.0`** | **`116.7`** | `8.6` | `81.1%` | `8.18 s` |
|  | **64K** | `59,925` | `28,882 + 31,043` | **`3070.4`** | **`118.3`** | `8.5` | `84.0%` | `11.22 s` |
|  | **128K** | `121,653` | `59,921 + 61,732` | **`2690.5`** | **`67.0`** | `14.9` | `74.7%` | `24.91 s` |
|  | **256K** | `241,770` | `121,649 + 120,121` | **`2541.3`** | **`95.2`** | `10.5` | `80.0%` | `48.74 s` |
| **Qwen4-35B (UD-Q8_K_XL)** *(v0.1.02)* | **5K** | `4,742` | `0 + 4,742` | **`1628.4`** | **`55.5`** | `18.0` | `85.2%` | `5.21 s` |
|  | **32K** | `28,909` | `4,738 + 24,171` | **`2223.7`** | **`56.5`** | `17.7` | `91.7%` | `13.14 s` |
|  | **64K** | `59,988` | `28,905 + 31,083` | **`3016.6`** | **`68.8`** | `14.5` | `88.8%` | `12.19 s` |
|  | **128K** | `121,759` | `59,984 + 61,775` | **`2197.1`** | **`65.1`** | `15.4` | `82.7%` | `30.15 s` |
|  | **256K** | `241,914` | `121,755 + 120,159` | **`2211.3`** | **`51.7`** | `19.3` | `75.0%` | `56.93 s` |
| **Qwen 3.6 (UD-IQ3_XXS)** | **5K** | `4,754` | `0 + 4,754` | **`2444.8`** | **`165.6`** | `6.0` | `68.6%` | `2.74 s` |
|  | **32K** | `29,288` | `4,096 + 25,192` | **`3078.2`** | **`179.3`** | `5.6` | `76.8%` | `8.94 s` |
|  | **64K** | `60,284` | `28,672 + 31,612` | **`2216.2`** | **`158.6`** | `6.3` | `76%` | `15.17 s` |
|  | **128K** | `122,270` | `59,392 + 62,878` | **`1583.6`** | **`155.0`** | `6.5` | `82.8%` | `40.73 s` |
|  | **256K** | `241,066` | `120,832 + 120,234` | **`1110.5`** | **`86.4`** | `11.6` | `60.4%` | `110.06 s` |
| **Gemma 4 (QAT-UD-Q4_K_XL)** | **5K** | `4,853` | `0 + 4,853` | **`2772.1`** | **`123.5`** | `8.1` | `71.9%` | `2.8 s` |
|  | **32K** | `29,900` | `4,096 + 25,804` | **`2456.3`** | **`75.0`** | `13.3` | `67%` | `12.25 s` |
|  | **64K** | `61,544` | `28,672 + 32,872` | **`1560.4`** | **`50.3`** | `19.9` | `64.1%` | `23.73 s` |
|  | **128K** | `124,826` | `61,440 + 63,386` | **`686.1`** | **`26.6`** | `37.5` | `73.7%` | `97.41 s` |
|  | **256K** | `246,106` | `122,880 + 123,226` | **`661.0`** | **`23.4`** | `42.8` | `65%` | `192.37 s` |
| **Inkling GSQ-RCO (IQ3_S)** | **5K** | `5,023` | `0 + 5,023` | **`1554.2`** | **`60.6`** | `16.5` | `58.5%` | `5.37 s` |
|  | **32K** | `30,928` | `4,096 + 26,832` | **`1587.7`** | **`54.1`** | `18.5` | `57.1%` | `19.39 s` |
|  | **64K** | `63,656` | `30,720 + 32,936` | **`1187.5`** | **`44.2`** | `22.6` | `31.6%` | `30.88 s` |
|  | **128K** | `129,105` | `63,488 + 65,617` | **`855.8`** | **`35.5`** | `28.2` | `42.1%` | `80.82 s` |
|  | **256K** | `254,540` | `129,024 + 125,516` | **`559.0`** | **`24.4`** | `41.1` | `36.4%` | `230.75 s` |
| **Inkling (UD-Q4_K_XL)** | **5K** | `5,023` | `0 + 5,023` | **`984.4`** | **`30.5`** | `32.8` | `64.4%` | `9.33 s` |
|  | **32K** | `30,928` | `4,096 + 26,832` | **`1176.8`** | **`27.5`** | `36.3` | `64.6%` | `27.63 s` |
|  | **64K** | `63,656` | `30,720 + 32,936` | **`643.3`** | **`20.9`** | `47.9` | `54.5%` | `57.61 s` |
|  | **128K** | `129,105` | `63,488 + 65,617` | **`458.3`** | **`19.9`** | `50.4` | `29.4%` | `150.31 s` |
|  | **256K** | `254,540` | `129,024 + 125,516` | **`533.8`** | **`18.3`** | `54.6` | `57.6%` | `243.26 s` |
| **QFN 80B (UD-IQ3_XXS)** | **5K** | `4,754` | `0 + 4,754` | **`541.1`** | **`34.3`** | `29.2` | `90%` | `12.54 s` |
|  | **32K** | `29,288` | `0 + 29,288` | **`1683.1`** | **`51.8`** | `19.3` | `76.8%` | `19.92 s` |
|  | **64K** | `60,284` | `16,384 + 43,900` | **`1620.5`** | **`48.8`** | `20.5` | `78.2%` | `29.8 s` |
|  | **128K** | `122,270` | `49,152 + 73,118` | **`1409.8`** | **`57.0`** | `17.6` | `83.5%` | `54.3 s` |
|  | **256K** | `241,066` | `114,688 + 126,378` | **`1347.0`** | **`40.6`** | `24.6` | `86.5%` | `97.39 s` |

> [!NOTE]
> **Key Finding at 256K Active Tokens (`v0.1.02`):**  
> At `241.8K–241.9K` active tokens in KV cache, **Qwen4-35B-A3B `UD-Q4_K_XL`** (`strata`) leads every model in **both prefill (`2,541.3 tok/s`) and decode (`95.2 tok/s`, `80.0%` MTP acceptance)**, while **`UD-Q8_K_XL`** holds **`2,211.3 tok/s`** prefill and **`51.7 tok/s`** decode (`75.0%` MTP acceptance) with exact needle recall ([raw/qwen4_depth_256k.json](raw/qwen4_depth_256k.json)). Among the earlier `v0.1.0` cohort, **Qwen3.8-Flash-Next 80B** holds `1,347.0 / 40.6 tok/s` and **Qwen3.6-35B-A3B** holds `1,110.5 / 86.4 tok/s`.

---

## 6. Full Release Benchmark Matrix (5 Models × 4 VRAM Tiers × 4 Context Windows)

Every cell below was measured fresh with cold prefix (`0` reused tokens), `--cache-bias 1`, uniform 8-bit KV (`q8_0` / `int8`), full context allocation, and `128` generated tokens (`temperature=0.0`).  
**Metrics reported per cell:** Prefill (`tok/s`), TTFT (`ms`), Decode (`tok/s`), TPOT (`ms/tok`), Draft Acceptance (`%`), Load Time (`s`), Engine VRAM (`GiB`), Total GPU VRAM incl. Desktop (`GiB`), VRAM Expert Residency (`slots / %`), and Peak Process RAM (`GiB`).

### 6.1 Qwen3.6-35B-A3B (UD-IQ3_XXS + MTP)

| VRAM Tier | Ctx | Prefill ~5K (tok/s) | TTFT (s) | Decode (tok/s) | TPOT (ms) | Draft Acc. | Load (s) | Engine / Total VRAM | VRAM Experts | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **20GB** | 32K | **`2570.9`** | `2.02` | **`178.3`** | `5.6` | `73.1%` | `19.72` | `14.21` / `15.45 GiB` | `10,496` (`100%`) | `1.07 GiB` |
| **20GB** | 64K | **`2823.6`** | `1.84` | **`187.4`** | `5.3` | `78.2%` | `7.06` | `14.68` / `16.48 GiB` | `10,496` (`100%`) | `1.07 GiB` |
| **20GB** | 128K | **`2858.5`** | `1.81` | **`180.8`** | `5.5` | `77.5%` | `6.57` | `15.20` / `17.02 GiB` | `10,496` (`100%`) | `1.08 GiB` |
| **20GB** | 256K | **`2810.8`** | `1.85` | **`187.4`** | `5.3` | `77.5%` | `6.58` | `16.67` / `18.31 GiB` | `10,496` (`100%`) | `1.09 GiB` |
| **16GB** | 32K | **`2588.4`** | `2.00` | **`108.8`** | `9.2` | `72.4%` | `6.57` | `13.96` / `15.36 GiB` | `10,092` (`96.2%`) | `1.62 GiB` |
| **16GB** | 64K | **`2716.0`** | `1.91` | **`118.6`** | `8.4` | `76.3%` | `6.05` | `13.83` / `15.30 GiB` | `9,774` (`93.1%`) | `1.96 GiB` |
| **16GB** | 128K | **`2163.4`** | `2.40` | **`102.8`** | `9.7` | `75.8%` | `6.07` | `13.92` / `15.45 GiB` | `9,090` (`86.6%`) | `2.69 GiB` |
| **16GB** | 256K | **`2536.9`** | `2.04` | **`89.8`** | `11.1` | `77.6%` | `5.05` | `13.54` / `15.29 GiB` | `7,710` (`73.5%`) | `4.16 GiB` |
| **12GB** | 32K | **`2561.8`** | `2.02` | **`111.3`** | `9.0` | `66%` | `4.55` | `9.74` / `11.13 GiB` | `6,276` (`59.8%`) | `5.14 GiB` |
| **12GB** | 64K | **`2275.2`** | `2.28` | **`114.6`** | `8.7` | `72.5%` | `4.56` | `9.83` / `11.17 GiB` | `5,935` (`56.5%`) | `5.46 GiB` |
| **12GB** | 128K | **`2392.1`** | `2.17` | **`110.2`** | `9.1` | `82.4%` | `4.06` | `9.67` / `11.11 GiB` | `5,252` (`50%`) | `6.16 GiB` |
| **12GB** | 256K | **`2334.0`** | `2.22` | **`103.2`** | `9.7` | `64.9%` | `3.53` | `9.78` / `11.17 GiB` | `3,888` (`37%`) | `7.51 GiB` |
| **8GB** | 32K | **`2131.5`** | `2.43` | **`83.6`** | `12.0` | `67.5%` | `2.52` | `5.78` / `7.15 GiB` | `2,539` (`24.2%`) | `8.94 GiB` |
| **8GB** | 64K | **`1860.7`** | `2.79` | **`90.0`** | `11.1` | `73.7%` | `2.53` | `5.79` / `7.26 GiB` | `2,198` (`20.9%`) | `9.34 GiB` |
| **8GB** | 128K | **`2026.4`** | `2.56` | **`87.3`** | `11.4` | `59.3%` | `2.02` | `5.78` / `7.31 GiB` | `1,515` (`14.4%`) | `10.26 GiB` |
| **8GB** | 256K | **`1953.2`** | `2.66` | **`52.6`** | `19.0` | `73.3%` | `1.52` | `5.78` / `7.19 GiB` | `150` (`1.4%`) | `12.07 GiB` |

### 6.2 Gemma-4-26B-A4B (QAT-UD-Q4_K_XL + MTP)

| VRAM Tier | Ctx | Prefill ~5K (tok/s) | TTFT (s) | Decode (tok/s) | TPOT (ms) | Draft Acc. | Load (s) | Engine / Total VRAM | VRAM Experts | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **20GB** | 32K | **`3134.1`** | `1.69` | **`139.3`** | `7.2` | `62.4%` | `15.14` | `14.98` / `16.37 GiB` | `3,840` (`100%`) | `1.21 GiB` |
| **20GB** | 64K | **`3329.4`** | `1.59` | **`141.9`** | `7.0` | `64.4%` | `7.57` | `15.31` / `16.71 GiB` | `3,840` (`100%`) | `1.21 GiB` |
| **20GB** | 128K | **`3328.2`** | `1.59` | **`155.2`** | `6.5` | `75%` | `7.09` | `15.98` / `17.37 GiB` | `3,840` (`100%`) | `1.22 GiB` |
| **20GB** | 256K | **`3305.8`** | `1.60` | **`138.4`** | `7.2` | `62.4%` | `7.08` | `17.31` / `18.70 GiB` | `3,840` (`100%`) | `1.24 GiB` |
| **16GB** | 32K | **`3161.3`** | `1.68` | **`92.7`** | `10.8` | `64.9%` | `6.55` | `13.77` / `15.16 GiB` | `3,450` (`89.8%`) | `2.25 GiB` |
| **16GB** | 64K | **`3079.2`** | `1.72` | **`105.4`** | `9.5` | `65.5%` | `6.58` | `13.77` / `15.14 GiB` | `3,344` (`87.1%`) | `2.78 GiB` |
| **16GB** | 128K | **`2820.3`** | `1.88` | **`112.7`** | `8.9` | `71.2%` | `6.06` | `13.77` / `15.14 GiB` | `3,131` (`81.5%`) | `3.37 GiB` |
| **16GB** | 256K | **`2568.4`** | `2.06` | **`85.0`** | `11.8` | `70.9%` | `5.56` | `13.77` / `15.14 GiB` | `2,705` (`70.4%`) | `4.79 GiB` |
| **12GB** | 32K | **`2759.3`** | `1.92` | **`109.1`** | `9.2` | `71.1%` | `4.57` | `9.77` / `11.14 GiB` | `2,167` (`56.4%`) | `5.64 GiB` |
| **12GB** | 64K | **`2706.6`** | `1.96` | **`119.8`** | `8.3` | `72.5%` | `4.55` | `9.77` / `11.14 GiB` | `2,060` (`53.6%`) | `5.91 GiB` |
| **12GB** | 128K | **`2681.4`** | `1.98` | **`114.8`** | `8.7` | `70%` | `4.55` | `9.80` / `11.17 GiB` | `1,847` (`48.1%`) | `6.54 GiB` |
| **12GB** | 256K | **`2461.5`** | `2.15` | **`98.5`** | `10.2` | `63.7%` | `3.54` | `9.77` / `11.17 GiB` | `1,421` (`37%`) | `7.86 GiB` |
| **8GB** | 32K | **`2344.6`** | `2.26` | **`95.0`** | `10.5` | `64.2%` | `3.04` | `5.78` / `7.17 GiB` | `883` (`23%`) | `9.84 GiB` |
| **8GB** | 64K | **`2240.8`** | `2.36` | **`96.3`** | `10.4` | `61.8%` | `2.53` | `5.78` / `7.17 GiB` | `776` (`20.2%`) | `10.28 GiB` |
| **8GB** | 128K | **`2215.2`** | `2.39` | **`81.9`** | `12.2` | `64%` | `2.53` | `5.78` / `7.17 GiB` | `563` (`14.7%`) | `11.12 GiB` |
| **8GB** | 256K | **`2097.5`** | `2.53` | **`54.4`** | `18.4` | `67.3%` | `2.02` | `5.78` / `7.17 GiB` | `137` (`3.6%`) | `12.76 GiB` |

### 6.3 Inkling-2-Mini GSQ-RCO (IQ3_S + DSpark)

| VRAM Tier | Ctx | Prefill ~5K (tok/s) | TTFT (s) | Decode (tok/s) | TPOT (ms) | Draft Acc. | Load (s) | Engine / Total VRAM | VRAM Experts | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **20GB** | 32K | **`1710.7`** | `3.21` | **`68.0`** | `14.7` | `60.7%` | `11.11` | `12.85` / `14.24 GiB` | `3,072` (`100%`) | `1.36 GiB` |
| **20GB** | 64K | **`2010.2`** | `2.73` | **`70.4`** | `14.2` | `64.9%` | `5.56` | `13.53` / `14.92 GiB` | `3,072` (`100%`) | `1.37 GiB` |
| **20GB** | 128K | **`1918.6`** | `2.86` | **`56.9`** | `17.6` | `63.1%` | `11.61` | `14.84` / `16.01 GiB` | `3,072` (`100%`) | `1.36 GiB` |
| **20GB** | 256K | **`1759.2`** | `3.12` | **`55.9`** | `17.9` | `65%` | `6.06` | `17.63` / `19.09 GiB` | `3,072` (`100%`) | `1.39 GiB` |
| **16GB** | 32K | **`1641.2`** | `3.34` | **`67.1`** | `14.9` | `67.9%` | `6.6` | `12.94` / `14.81 GiB` | `3,072` (`100%`) | `1.35 GiB` |
| **16GB** | 64K | **`1929.7`** | `2.84` | **`65.9`** | `15.2` | `64.9%` | `5.59` | `13.31` / `15.05 GiB` | `3,072` (`100%`) | `1.37 GiB` |
| **16GB** | 128K | **`1690.0`** | `3.24` | **`49.4`** | `20.2` | `66%` | `5.08` | `13.77` / `15.29 GiB` | `2,753` (`89.6%`) | `2.43 GiB` |
| **16GB** | 256K | **`1300.0`** | `4.22` | **`52.7`** | `19.0` | `75%` | `4.05` | `13.67` / `15.32 GiB` | `1,791` (`58.3%`) | `4.52 GiB` |
| **12GB** | 32K | **`1523.1`** | `3.60` | **`42.5`** | `23.6` | `75.9%` | `4.09` | `9.77` / `11.21 GiB` | `2,029` (`66%`) | `4.58 GiB` |
| **12GB** | 64K | **`1304.9`** | `4.20` | **`44.2`** | `22.6` | `81.1%` | `4.08` | `9.76` / `11.16 GiB` | `1,769` (`57.6%`) | `4.62 GiB` |
| **12GB** | 128K | **`1115.4`** | `4.92` | **`38.5`** | `26.0` | `80.3%` | `3.56` | `9.43` / `11.18 GiB` | `1,315` (`42.8%`) | `5.86 GiB` |
| **12GB** | 256K | **`938.9`** | `5.84` | **`27.3`** | `36.6` | `66.1%` | `2.56` | `9.75` / `11.65 GiB` | `406` (`13.2%`) | `9.11 GiB` |
| **8GB** | 32K | **`915.3`** | `5.99` | **`34.2`** | `29.2` | `71.4%` | `2.57` | `5.78` / `7.25 GiB` | `621` (`20.2%`) | `8.29 GiB` |
| **8GB** | 64K | **`940.0`** | `5.83` | **`26.1`** | `38.3` | `60.7%` | `2.06` | `5.77` / `7.29 GiB` | `384` (`12.5%`) | `9.14 GiB` |
| **8GB** | 128K | **`836.6`** | `6.55` | **`15.5`** | `64.7` | `79.3%` | `1.53` | `6.25` / `7.77 GiB` | `0` (`0%`) | `10.27 GiB` |
| **8GB** | 256K | — | — | — | — | — | — | Exceeds 8GB (needs `8.58 GiB` eng) | `0` | — |

### 6.4 Inkling-2-Mini (UD-Q4_K_XL + DSpark)

| VRAM Tier | Ctx | Prefill ~5K (tok/s) | TTFT (s) | Decode (tok/s) | TPOT (ms) | Draft Acc. | Load (s) | Engine / Total VRAM | VRAM Experts | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **20GB** | 32K | **`1564.3`** | `3.50` | **`54.0`** | `18.5` | `61.5%` | `16.66` | `18.03` / `19.21 GiB` | `2,919` (`95%`) | `2.36 GiB` |
| **20GB** | 64K | **`1232.9`** | `4.45` | **`41.3`** | `24.2` | `66.7%` | `9.16` | `18.00` / `19.29 GiB` | `2,833` (`92.2%`) | `3.23 GiB` |
| **20GB** | 128K | **`1160.7`** | `4.72` | **`40.4`** | `24.7` | `61.4%` | `8.15` | `18.02` / `19.26 GiB` | `2,666` (`86.8%`) | `4.21 GiB` |
| **20GB** | 256K | **`949.8`** | `5.77` | **`35.0`** | `28.6` | `71.4%` | `7.14` | `18.03` / `19.26 GiB` | `2,131` (`69.4%`) | `7.09 GiB` |
| **16GB** | 32K | **`1118.7`** | `4.90` | **`36.2`** | `27.6` | `63.4%` | `7.16` | `13.77` / `14.90 GiB` | `2,220` (`72.3%`) | `6.79 GiB` |
| **16GB** | 64K | **`978.5`** | `5.60` | **`31.1`** | `32.2` | `58.3%` | `7.62` | `14.12` / `15.25 GiB` | `1,793` (`58.4%`) | `6.61 GiB` |
| **16GB** | 128K | **`842.2`** | `6.51` | **`36.2`** | `27.6` | `57.7%` | `7.1` | `13.74` / `15.00 GiB` | `1,518` (`49.4%`) | `7.92 GiB` |
| **16GB** | 256K | **`837.4`** | `6.55` | **`38.1`** | `26.2` | `75%` | `5.09` | `13.63` / `15.08 GiB` | `970` (`31.6%`) | `10.83 GiB` |
| **12GB** | 32K | **`868.6`** | `6.31` | **`41.6`** | `24.0` | `73.2%` | `5.6` | `9.63` / `11.04 GiB` | `1,101` (`35.8%`) | `10.12 GiB` |
| **12GB** | 64K | **`854.7`** | `6.41` | **`38.5`** | `25.9` | `66.7%` | `5.1` | `9.81` / `11.00 GiB` | `958` (`31.2%`) | `10.94 GiB` |
| **12GB** | 128K | **`848.2`** | `6.46` | **`32.1`** | `31.1` | `56.8%` | `4.58` | `9.83` / `11.03 GiB` | `683` (`22.2%`) | `12.70 GiB` |
| **12GB** | 256K | **`721.0`** | `7.60` | **`19.7`** | `50.8` | `70.4%` | `3.08` | `9.75` / `10.99 GiB` | `136` (`4.4%`) | `14.27 GiB` |
| **8GB** | 32K | **`749.5`** | `7.31` | **`22.2`** | `45.0` | `71.2%` | `4.09` | `5.73` / `7.06 GiB` | `264` (`8.6%`) | `14.06 GiB` |
| **8GB** | 64K | **`695.7`** | `7.88` | **`19.2`** | `52.1` | `73.1%` | `3.58` | `5.59` / `6.99 GiB` | `121` (`3.9%`) | `14.22 GiB` |
| **8GB** | 128K | **`698.4`** | `7.85` | **`14.6`** | `68.3` | `78.4%` | `3.06` | `6.44` / `7.70 GiB` | `0` (`0%`) | `14.47 GiB` |
| **8GB** | 256K | — | — | — | — | — | — | Exceeds 8GB (needs `9.01 GiB` eng) | `0` | — |

### 6.5 Qwen3.8-Flash-Next 80B (UD-IQ3_XXS + MTP)

| VRAM Tier | Ctx | Prefill 5K / 15K (tok/s) | TTFT 5K / 15K (s) | Decode 5K / 15K (tok/s) | TPOT 15K (ms) | MTP Acc. | Load (s) | Engine / Total VRAM | VRAM Experts | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **20GB** | 32K | `655.1` / **`1548.1`** | `7.92` / `9.75` | `51.3` / **`63.0`** | `15.9` | `78.6%` | `13.28` | `17.78` / `18.97 GiB` | `6,033` (`24.5%`) | `5.92 GiB` |
| **20GB** | 64K | `660.7` / **`1410.0`** | `7.85` / `10.71` | `40.5` / **`59.9`** | `16.7` | `79.3%` | `12.22` | `18.19` / `19.37 GiB` | `5,782` (`23.5%`) | `5.93 GiB` |
| **20GB** | 128K | `630.3` / **`1557.9`** | `8.23` / `9.69` | `40.5` / **`51.5`** | `19.4` | `73.1%` | `11.73` | `17.89` / `19.06 GiB` | `5,276` (`21.5%`) | `5.94 GiB` |
| **20GB** | 256K | `608.3` / **`1561.2`** | `8.53` / `9.67` | `33.1` / **`38.9`** | `25.7` | `71.9%` | `10.24` | `17.67` / `18.83 GiB` | `4,169` (`17%`) | `5.96 GiB` |
| **16GB** | 32K | `623.8` / **`1567.2`** | `8.32` / `9.63` | `37.2` / **`42.1`** | `23.7` | `85.9%` | `10.2` | `14.00` / `15.21 GiB` | `4,020` (`16.4%`) | `8.68 GiB` |
| **16GB** | 64K | `606.8` / **`1410.3`** | `8.55` / `10.70` | `26.1` / **`33.7`** | `29.7` | `84%` | `10.21` | `14.01` / `15.19 GiB` | `3,764` (`15.3%`) | `8.32 GiB` |
| **16GB** | 128K | `584.8` / **`1685.0`** | `8.87` / `8.96` | `27.3` / **`38.7`** | `25.8` | `80.2%` | `9.7` | `14.06` / `15.38 GiB` | `3,262` (`13.3%`) | `7.94 GiB` |
| **16GB** | 256K | `599.2` / **`1455.0`** | `8.66` / `10.37` | `22.5` / **`29.3`** | `34.1` | `77%` | `9.18` | `14.04` / `15.10 GiB` | `2,253` (`9.2%`) | `9.23 GiB` |
| **12GB** | 32K | `586.8` / **`845.1`** | `8.84` / `17.86` | `17.8` / **`26.2`** | `38.1` | `80.9%` | `9.07` | `10.09` / `11.23 GiB` | `1,912` (`7.8%`) | `11.66 GiB` |
| **12GB** | 64K | `588.4` / **`853.9`** | `8.82` / `17.68` | `18.6` / **`19.3`** | `51.9` | `71.7%` | `9.1` | `10.16` / `11.37 GiB` | `1,663` (`6.8%`) | `10.74 GiB` |
| **12GB** | 128K | `546.6` / **`625.4`** | `9.49` / `24.14` | `14.3` / **`22.0`** | `45.5` | `78.4%` | `9.1` | `10.06` / `11.36 GiB` | `1,164` (`4.7%`) | `9.93 GiB` |
| **12GB** | 256K | `136.0` / **`140.7`** | `38.16` / `107.27` | `10.3` / **`9.3`** | `107.4` | `78.6%` | `7.56` | `10.55` / `11.58 GiB` | `171` (`0.7%`) | `7.87 GiB` |
| **8GB** | 32K | — | — | — | — | — | — | Exceeds 8 GB w/ MTP (see plain below) | `0` | — |
| **8GB** | 64K | — | — | — | — | — | — | Exceeds 8 GB w/ MTP (see plain below) | `0` | — |
| **8GB** | 128K | — | — | — | — | — | — | Exceeds 8 GB w/ MTP (see plain below) | `0` | — |
| **8GB** | 256K | — | — | — | — | — | — | Exceeds 8 GB w/ MTP (see plain below) | `0` | — |
| **8GB** *(no MTP)* | 32K | `134.5` / **`142.8`** | `38.57` / `105.71` | `9.9` / **`10.5`** | `95.2` | `off` | `8.61` | `6.51` / `7.68 GiB` | `259` (`1.1%`) | `8.45 GiB` |
| **8GB** *(no MTP)* | 64K | `134.1` / **`140.2`** | `38.69` / `107.63` | `6.7` / **`7.5`** | `132.4` | `off` | `8.08` | `6.47` / `7.67 GiB` | `30` (`0.1%`) | `8.02 GiB` |

---

## 7. Practical Guidance for Release Notes Readers

1. **System RAM Recommendations (Important for 8–12 GB GPUs):**
   - When experts spill out of VRAM, Pro-Strata holds overflow experts in system RAM (or streams unbuffered from NVMe for 80 GB QFN).
   - **Qwen 3.6 (UD-IQ3_XXS) / Gemma 4 (QAT-UD-Q4_K_XL) / Inkling GSQ-RCO (IQ3_S)**: Peak process RAM stays `1.1–1.4 GiB` when 100% resident on 20 GB, scaling up to **`8.5–13.1 GiB`** on 8 GB GPUs — **16 GB system RAM minimum, 32 GB recommended**.
   - **Inkling (UD-Q4_K_XL)**: Uses up to **`14.8 GiB`** RAM on 8–12 GB GPUs — **32 GB system RAM recommended**.
   - **QFN 80B (UD-IQ3_XXS)**: Auto-tunes its pinned RAM cache (`2–5 GiB`) and streams cold experts unbuffered from NVMe (`~6–12 GiB` total process RAM); an NVMe SSD is strongly recommended.
2. **VRAM Tier Simulation Methodology:**
   - All four tiers were measured on the same RTX 3080 20 GB (`20,480 MiB`) with `--vram-reserve-mib`: `auto` (20 GB), `5376` (16 GB), `9472` (12 GB), and `13568` (8 GB).
   - Actual GPU VRAM usage was sampled via `nvidia-smi` before load, after load, and during inference, ensuring every reported cell stays strictly within its simulated physical GPU's usable VRAM budget (including Windows desktop overhead).
   - Because all four tiers share RTX 3080's `760 GB/s` memory bandwidth, users on narrower-bus 8–12 GB GPUs (e.g., RTX 4060 8 GB / RTX 3060 12 GB at `272–360 GB/s`) should expect VRAM-bound decode speeds to scale proportionally with their card's memory bandwidth while RAM/SSD-spilling speeds scale with DDR4/DDR5 and PCIe/NVMe bandwidth.
3. **Cache Bias (`--cache-bias 1`) & Quality:**
   - All benchmarks ran with `--cache-bias 1` (recommended default for partial-VRAM GPUs). Exact-answer 50-question accuracy gates verified zero accuracy loss at `--cache-bias 1` (see [README.md](../README.md#cache-bias-speed-vs-accuracy)).
4. **First-Turn vs Multi-Turn Warmup:**
   - Matrix runs (Section 6) are fresh single-turn cold loads; in sustained multi-turn PROMPIT sessions, adaptive VRAM expert caching and prefix reuse further increase decode speeds (as seen on QFN Turn 1 `51.3 tok/s` → Turn 2 `63.0 tok/s`).

---

## 8. Raw Evidence & Artifacts

- **Phase A Raw Matrix (82 runs — 80 standard + 2 QFN 8 GB plain)**: [release_metrics_matrix.json](raw/release_metrics_matrix.json)
- **Phase B Raw Filled-Context Depth Sweep (25 runs up to 254.5K tokens)**: [release_metrics_depth.json](raw/release_metrics_depth.json)
- **Graphs**: [17_release_vram_scaling.svg](graphs/17_release_vram_scaling.svg), [18_release_context_window_matrix.svg](graphs/18_release_context_window_matrix.svg), [19_release_filled_depth_256k.svg](graphs/19_release_filled_depth_256k.svg)
