<p align="center">
  <img src="docs/media/pro-strata-logo.svg" alt="Pro-Strata logo" width="96" height="96">
</p>

<p align="center">
  <a href="#expected-speeds-across-gpus-v0102">Benchmarks</a> ·
  <a href="#long-context-scaling-up-to-256k">256K scaling</a> ·
  <a href="#steam-deck-amd-rdna2-gfx1033-rocm-102-hip--v0102">Steam Deck</a> ·
  <a href="#cache-bias-speed-vs-accuracy">Cache bias</a> ·
  <a href="#whats-new-in-v0102">What's new</a> ·
  <a href="#build">Build</a> ·
  <a href="#automatic-engine-selection">Engine</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/MODELS.md">Models</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/HOW_IT_WORKS.md">How it works</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/TROUBLESHOOTING.md">Troubleshooting</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/SECURITY.md">Security</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/UPSTREAM.md">Changes from upstream</a>
</p>

# Pro-Strata

**Pro-Strata** ([PROMPIT](https://github.com/Noriel-cb/prompit) + Strata) runs large Mixture-of-Experts (MoE) models on everyday hardware: gaming PCs, laptops, and handhelds. It keeps the most-used experts in VRAM and streams the rest from RAM or SSD.

This is a fork of [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata), built on [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and [Strata](https://github.com/Niko1221/Strata). The core engines are their work; full credits live in [ACKNOWLEDGEMENTS.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/ACKNOWLEDGEMENTS.md). Hardware support reflects what is on hand to test, with more coming soon.

**Recommended quantizations:** **[Unsloth](https://huggingface.co/unsloth)** Dynamic GGUFs (`UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_XL`, `UD-Q8_K_XL`, MTP drafts) or **[ISTA-DASLab](https://huggingface.co/ISTA-DASLab)** `GSQ-RCO` GGUFs (`IQ3_S`, matching DSpark drafters).

## Expected speeds across GPUs (v0.1.02)

**Hardware / OS:** NVIDIA GeForce RTX 3080 20 GB (`sm_86`, Driver `616.56`, held to 16 / 12 / 8 GB via `--vram-reserve-mib`), AMD Ryzen 7 7800X3D, 32 GB DDR5, Samsung 990 PRO NVMe SSD, Windows 11 x64 (`Version 10.0.26300.10075`) · `--cache-bias 1`, uniform 8-bit KV (`q8_0` / `int8`), Vision (`--mmproj`) + MTP / DSpark where available.

<p align="center">
  <img src="proofs-and-benchmarks/graphs/28_pc_all_models_vram_tiers.svg" alt="v0.1.02 PC cross-model prefill and decode across 20, 16, 12, and 8 GB VRAM tiers for Qwen4-35B-A3B UD-Q4_K_XL and UD-Q8_K_XL, Qwen3.8-Flash-Next 80B UD-IQ3_XXS, Qwen3.6-35B-A3B UD-IQ3_XXS, Gemma-4-26B-A4B QAT-UD-Q4_K_XL, and Inkling-2-Mini GSQ-RCO IQ3_S" width="100%">
</p>

<p align="center">
  <img src="proofs-and-benchmarks/graphs/31_qwen4_pc_kv_context_matrix.svg" alt="v0.1.02 full 12-cell KV x Context + Vision matrix comparing Qwen4-35B-A3B UD-Q4_K_XL, UD-Q8_K_XL, and Qwen3.8-Flash-Next 80B UD-IQ3_XXS across fp16, q8_0, and q4_0 KV from 16K to 128K plus 640x480 PNG vision on RTX 3080 20 GB" width="100%">
</p>

<p align="center">
  <img src="proofs-and-benchmarks/graphs/33_qwen4_vs_llamacpp.svg" alt="v0.1.02 Pro-Strata vs llama.cpp b12973 unbiased parity and decode speedup on Qwen4-35B-A3B UD-Q4_K_XL and UD-Q8_K_XL (fp16 KV, cache-bias 0)" width="100%">
</p>

- **Qwen4-35B-A3B (`UD-Q4_K_XL` & `UD-Q8_K_XL`, `strata`):** Leads 20 GB prefill across all supported models (`3,691 tok/s` Q4; `3,735 / 144.8 tok/s` Vision 32K) and beats QFN 80B across all 13 KV×Context + Vision cells with **100% token-for-token factual parity** vs. `llama.cpp` (**4.06×–5.14×** faster unbiased decode on Q4).
- **QFN 80B & `strata-poly` models:** Every QFN 80B KV×Context cell clears `1,649–2,237 tok/s` on 20 GB (with 1.44×–3.54× faster WDDM decode), while Qwen 3.6, Gemma 4, and Inkling 2 Mini scale cleanly from 20 GB down to 8 GB.
- **Full proofs & test suites:** 24/24 Windows CUDA/frontend suites and 12/12 Steam Deck HIP suites pass (`0` failures) — [Qwen4-35B report](proofs-and-benchmarks/qwen4-35b-support.md) · [QFN prefill report](proofs-and-benchmarks/qfn-prefill-opt.md) · [All-models report](proofs-and-benchmarks/all-models-pc-and-deck.md).

<details>
<summary><b>v0.1.02 verified 20 / 16 / 12 / 8 GB PC matrix &amp; QFN 12-cell table (Windows 11 x64, RTX 3080 20 GB)</b></summary>

**Windows 11 x64 (`sm_86`, CUDA 12.9, Driver `616.56`, 32K ctx on 12–20 GB / 16K ctx on 8 GB, `q8_0` / `int8` KV, `--cache-bias 1`, cold unique prompts):**

| Model & Quant (Engine) | 20 GB (Prefill / Decode) | 16 GB (Prefill / Decode) | 12 GB (Prefill / Decode) | 8 GB (Prefill / Decode) |
| --- | --- | --- | --- | --- |
| **Qwen4-35B-A3B UD-Q4_K_XL** *(Vision + Embedded MTP, `strata`)* | **`3,691.4`** / **`129.0 tok/s`** *(64K: `3,659.4`, 128K: `3,634.9`, Vision: `3,735.4 / 144.8`)* | **`3,370.5`** / **`79.4 tok/s`** *(5K tg: `110.0`)* | **`2,337.5`** / **`102.2 tok/s`** | **`2,841.0`** / **`99.2 tok/s`** *(7.18× / 6.79× vs. QFN)* |
| **Qwen4-35B-A3B UD-Q8_K_XL** *(Vision + Embedded MTP, `strata`)* | **`3,026.4`** / **`78.5 tok/s`** *(64K: `3,366.5`, 16K: `3,350.2`, Vision 15K: `3,216.5 / 93.6`)* | **`3,020.0`** / **`61.2 tok/s`** | **`2,765.7`** / **`53.0 tok/s`** | **`2,290.9`** / **`33.7 tok/s`** *(5.79× / 2.31× vs. QFN)* |
| **Qwen3.8-Flash-Next 80B UD-IQ3_XXS** *(Vision + MTP, `strata`)* | **`2,236.6`** / **`67.9 tok/s`** *(5K: `954.7`)* | **`2,143.2`** / **`61.2 tok/s`** *(5K: `885.8`)* | **`1,836.2`** / **`30.7 tok/s`** *(1.83×)* | **`395.8`** / **`14.6 tok/s`** *(2.73×; `q4_0`: `404.8`)* |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** *(`strata-poly`)* | **`3,612.0`** / **`192.0 tok/s`** *(16K–128K: `3,045–3,866`)* | **`3,822.8`** / **`160.2 tok/s`** | **`2,119.7`** / **`119.4 tok/s`** | **`2,561.2`** / **`103.6 tok/s`** |
| **Gemma-4-26B-A4B QAT-UD-Q4_K_XL** *(Vision + MTP, `strata-poly`)* | **`3,080.6`** / **`142.9 tok/s`** *(16K: `3,759.9 / 156.4`)* | **`2,596.6`** / **`95.3 tok/s`** | **`1,882.4`** / **`121.5 tok/s`** | **`3,027.8`** / **`89.5 tok/s`** |
| **Inkling-2-Mini GSQ-RCO IQ3_S** *(Vision + DSpark, `strata-poly`)* | **`1,852.0`** / **`58.1 tok/s`** *(16K: `2,059.2 / 70.9`)* | **`1,775.3`** / **`44.2 tok/s`** *(5K: `2,047.0 / 71.2`)* | **`1,648.1`** / **`43.8 tok/s`** | **`1,238.5`** / **`56.0 tok/s`** |

**QFN 80B (`Qwen3.8-Flash-Next 80B UD-IQ3_XXS`, Vision + MTP, `--cache-bias 1`) full 12-cell KV × Context matrix on 20 GB RTX 3080 (interleaved Baseline → Optimized):**

| Context | `fp16` KV (Base → Opt) | `q8_0` KV (Base → Opt) | `q4_0` KV (Base → Opt) |
| --- | --- | --- | --- |
| **16K** *(15.3K tok)* | `1,378.7` → **`1,806.3 tok/s`** *(+31.0%)* | `1,794.0` → **`1,934.8 tok/s`** *(+7.8%)* | `1,683.8` → **`1,742.8 tok/s`** *(+3.5%)* |
| **32K** *(29.5K tok)* | `1,428.4` → **`2,003.1 tok/s`** *(+40.2%)* | `1,839.3` → **`2,046.5 tok/s`** *(+11.3%; tier run `2,236.6`)* | `1,716.1` → **`2,005.6 tok/s`** *(+16.9%; tier run `2,140.2`)* |
| **64K** *(59.0K tok)* | `1,409.6` → **`2,067.5 tok/s`** *(+46.7%)* | `1,787.8` → **`2,084.6 tok/s`** *(+16.6%)* | `1,685.1` → **`1,648.9 tok/s`** *(29K: `1,614.3`)* |
| **128K** *(60.0K tok)* | `1,414.7` → **`2,100.7 tok/s`** *(+48.5%)* | `1,730.6` → **`2,110.5 tok/s`** *(29.5K; 60K: `1,996.4`)* | `1,605.0` → **`2,100.5 tok/s`** *(+30.9%)* |
| **Vision 32K** *(640×480 PNG + 29K)* | — | `1,878.4` → **`2,029.3 tok/s`** *(decode `38.3 → 79.1`)* | — |

Full raw JSONs, live GPU telemetry, and parity checks: [qwen4-35b-support.md](proofs-and-benchmarks/qwen4-35b-support.md) · [qfn-prefill-opt.md](proofs-and-benchmarks/qfn-prefill-opt.md) · [all-models-pc-and-deck.md](proofs-and-benchmarks/all-models-pc-and-deck.md).

</details>

## Long-context scaling up to 256K (v0.1.02)

Active KV depth from **5K → 256K** (`241K–255K` live tokens) on RTX 3080 20 GB · uniform 8-bit KV, `--cache-bias 1`.

<p align="center">
  <img src="proofs-and-benchmarks/graphs/19_release_filled_depth_256k.svg" alt="v0.1.02 real filled-context depth scaling from 5K to 256K active tokens in KV cache on RTX 3080 20 GB across Qwen4-35B UD-Q4_K_XL, Qwen4-35B UD-Q8_K_XL, Qwen 3.6 UD-IQ3_XXS, Gemma 4 Q4_K_XL, Inkling GSQ-RCO IQ3_S, Inkling UD-Q4_K_XL, and QFN 80B UD-IQ3_XXS" width="100%">
</p>

- **Qwen4-35B (`UD-Q4_K_XL`, `strata`)** leads all models at 241.8K active tokens in both prefill (**`2,541 tok/s`**) and decode (**`95.2 tok/s`**, `80.0%` MTP acc); **`UD-Q8_K_XL`** holds **`2,211 / 51.7 tok/s`** with exact needle recall at 241.9K tokens.

<details>
<summary><b>5K → 256K filled-depth summary</b></summary>

| Model | 5K (Prefill / Decode) | 64K (Prefill / Decode) | 128K (Prefill / Decode) | 256K (Prefill / Decode) |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B UD-Q4_K_XL** *(`strata`)* | `2,153` / `116.2 tok/s` | **`3,070`** / `118.3 tok/s` | **`2,691`** / `67.0 tok/s` | **`2,541`** / **`95.2 tok/s`** |
| **Qwen4-35B UD-Q8_K_XL** *(`strata`)* | `1,628` / `55.5 tok/s` | **`3,017`** / `68.8 tok/s` | **`2,197`** / `65.1 tok/s` | **`2,211`** / `51.7 tok/s` |
| **Qwen 3.6 UD-IQ3_XXS** *(`strata-poly`)* | `2,445` / `165.6 tok/s` | `2,216` / `158.6 tok/s` | `1,584` / `155.0 tok/s` | `1,111` / `86.4 tok/s` |
| **Gemma 4 QAT-UD-Q4_K_XL** *(`strata-poly`)* | `2,772` / `123.5 tok/s` | `1,560` / `50.3 tok/s` | `686` / `26.6 tok/s` | `661` / `23.4 tok/s` |
| **Inkling-2-Mini GSQ-RCO IQ3_S** *(`strata-poly`)* | `1,554` / `60.6 tok/s` | `1,188` / `44.2 tok/s` | `856` / `35.5 tok/s` | `559` / `24.4 tok/s` |
| **QFN 80B UD-IQ3_XXS** *(`strata`)* | `541` / `34.3 tok/s` | `1,621` / `48.8 tok/s` | `1,410` / `57.0 tok/s` | `1,347` / `40.6 tok/s` |

Full depth tables, raw JSON, and allocation curves: [proofs-and-benchmarks/release-metrics.md](proofs-and-benchmarks/release-metrics.md) · [raw/qwen4_depth_256k.json](proofs-and-benchmarks/raw/qwen4_depth_256k.json).

</details>

## Steam Deck (AMD RDNA2 `gfx1033`, ROCm 10.2 HIP — v0.1.02)

Native `gfx1033` HIP builds on Steam Deck (`AMD Custom APU 0405`, 16 GB LPDDR5 shared memory, SteamOS `Linux 7.2.7`, `8K` ctx, `--cache-bias 1`, `12 GB` RAM cap, `7,400 MiB` GTT guard; `12/12` native `gfx1033` unit/frontend suites PASS).

<p align="center">
  <img src="proofs-and-benchmarks/graphs/29_steam_deck_all_models.svg" alt="v0.1.02 Steam Deck AMD RDNA2 gfx1033 ROCm 10.2 HIP prefill and decode across Qwen4-35B-A3B UD-IQ3_XXS and UD-IQ4_XS, Qwen3.8-Flash-Next 80B UD-IQ3_XXS, Qwen3.6-35B-A3B UD-IQ3_XXS, Gemma-4-26B-A4B QAT-UD-Q4_K_XL, and Inkling-2-Mini GSQ-RCO-Q2_K_XL" width="100%">
</p>

<details>
<summary><b>Steam Deck v0.1.02 numbers &amp; setup</b></summary>

| Model & Quant (`gfx1033` HIP, 8K ctx, `--cache-bias 1`) | KV | Prompt Tokens | Prefill (tok/s) | Decode (tok/s) | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Qwen4-35B-A3B UD-IQ3_XXS** *(Vision + Embedded MTP, `strata`)* | `q8_0` / `q4_0` / `fp16` | `905` / `2,969` | **`94.6–99.6` / `150.4–164.3`** | **`13.6–15.7` / `13.6–18.0`** | **#1 Deck prefill** (**4.06×–4.35× pp / 5.67×–6.88× tg** vs. QFN); Vision `64.6 / 17.7` (`STRATA42` exact) |
| **Qwen4-35B-A3B UD-IQ4_XS** *(Vision + Embedded MTP, `strata`)* | `q8_0` / `q4_0` / `fp16` | `905` / `2,969` | **`89.9–91.6` / `141.4–153.0`** | **`11.4–12.9` / `11.2–16.5`** | Higher-precision 4-bit quant (**2,337–2,363 slots, 96.5% hit**); unbiased `cb0` `112.9 / 5.8–6.3 tok/s`; Vision `60.8 / 16.8` |
| **Qwen3.8-Flash-Next 80B UD-IQ3_XXS** *(Vision + MTP, `strata`)* | `q8_0` | `891` / `2,806` | **`24.5` / `39.0`** | **`1.9` / `2.4`** | **+14.0% prefill / +26.3% decode** vs. v0.1.0 (`34.2 / 1.9`) |
| **Qwen3.8-Flash-Next 80B UD-IQ3_XXS** *(Vision + MTP, `strata`)* | `q4_0` | `891` / `2,806` | **`24.1` / `37.8`** | **`1.9` / `2.8`** | Interleaved A/B vs. v0.1.0 (`37.5 / 2.7`) |
| **Qwen3.8-Flash-Next 80B UD-IQ3_XXS** *(Vision + MTP, `strata`)* | `fp16` | `891` / `2,806` | **`24.3` / `36.8`** | **`1.8` / `2.6`** | Interleaved A/B vs. v0.1.0 (`37.6 / 2.5`) |
| **Qwen3.6-35B-A3B UD-IQ3_XXS** *(`strata-poly`)* | `q8_0` / `q4_0` | `891` / `2,806` | **`88.5–93.0` / `156.9–154.7`** | **`14.1–12.9` / `18.9–19.3`** | Wave32 DP4A `slots_grouped` + 16-lane sub-warp |
| **Gemma-4-26B-A4B QAT-UD-Q4_K_XL** *(+ MTP, `strata-poly`)* | `int8` | `940` / `2,965` | **`112.7` / `163.5`** | **`10.3` / `13.2`** | `--vram-reserve-mib 2048` |
| **Inkling-2-Mini GSQ-RCO Q2_K_XL** *(Vision + DSpark, `strata-poly`)* | `q8_0` | `1,034` / `3,263` | **`24.8` / `47.3`** | **`5.1` / `6.1`** | `--vram-reserve-mib 2048` |

See [docs/AMD_HIP.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/AMD_HIP.md#steam-deck-gfx1033-van-gogh-apu-pro-strata) for ROCm/HIP setup and [proofs-and-benchmarks/all-models-pc-and-deck.md](proofs-and-benchmarks/all-models-pc-and-deck.md) for full raw JSONs.

</details>

## Cache bias: speed vs. accuracy

`--cache-bias F` (off by default) adds `F` to the router score of experts already cached in VRAM, nudging tokens toward experts that don't need a RAM/SSD fetch. Supported across `strata-poly` MoE families and forwarded to `strata` (`STRATA_ROUTE_PRIOR`) for Qwen4-35B and Qwen3.8-Flash-Next.

<p align="center">
  <img src="docs/media/cache-bias-tradeoff.svg" alt="Cache bias speed vs accuracy: bias 1 is the sweet spot at 44 tok/s (2.7x faster) and 48 of 50 correct, while accuracy drops sharply from bias 2 onward" width="100%">
</p>

<p align="center">
  <img src="docs/media/cache-bias-prompit.svg" alt="PROMPIT 260-question benchmark: accuracy holds through bias 1.5 (79.2% at 1, 78.5% at 1.5 vs 80.0% baseline), answer time halves at bias 1, but garbled ANSWER labels spike to 148/260 at bias 1.5" width="100%">
</p>

- **Bias `1.0` is the sweet spot:** **2.7× faster** decode with no measurable accuracy loss (`48/50` exact, `−0.8 pts` on PROMPIT — inside run-to-run noise); full turn times roughly halve.
- **Stop before `1.5+`:** Strict formatting degrades at `1.5` (`148/260` garbled `ANSWER:` labels) and accuracy drops sharply at `2.0+` (`−7.3 pts`, *p* = 0.002; `26.9%` at `3.0`).
- **Prefill (`v0.1.01+`):** `strata` also applies `--cache-bias` during prefill (`STRATA_PF_ROUTE_PRIOR`, opt-out `=0`), cutting cold SSD reads by >50% while keeping `--cache-bias 0` exact.

<p align="center">
  <img src="docs/media/cache-bias-answers.svg" alt="Accuracy heatmap by question type: word reversal and multiplication degrade first, while unit conversions and primes hold up longest" width="100%">
</p>

<details>
<summary><b>50-question &amp; speed benchmark: methodology and full tables</b></summary>

| Item | Detail |
| --- | --- |
| **Machine** | RTX 3080 20 GB (also driving display), AMD Ryzen 7 7800X3D, Samsung 990 PRO 1 TB NVMe SSD |
| **RAM** | 14 GB (WSL2 limit; host has 32 GB DDR5 4800 MT/s, remainder kept by Windows) |
| **OS / Driver** | Windows 11 Home (build 26300) + WSL2 Ubuntu 26.04; NVIDIA driver 616.56 |
| **Model** | Unsloth Qwen3.8-Flash-Next `UD-IQ3_XXS` (83.6 GB on WSL disk), projector, and MTP draft `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` |
| **Launch** | `--max-context 32768 --kv q8_0 --threads 12 --tail-skip 0 --vram-reserve-mib 1024 --mmproj ... --draft-model ... --cache-bias F` |
| **Speed suite** | Fresh load; two short prompts (512 tokens each, thinking on); 4K, 20K, and 30K prompts; 7 quick checks (thinking off). Temp 0, seed 1. |
| **Answer test** | 50 computed-answer questions, thinking off: 12 multiplication; 6 each of word problems, clock times, sorting, letter counts, unit conversions; 4 primes; 4 word reversals. |
| **Order & date** | Alternating low-to-high and high-to-low (bias 2.5 added after pass 1); bias 0 run twice per pass to show drift. Measured 18 Nov 2026. |

Speed, median (min–max), tokens/s. The 30K prompt reuses the 20K prompt from KV cache, so prefill is reported at 20K:

| Bias | Short-prompt gen | vs. bias 0 | Gen after 30K | 20K prefill | Cache hit rate |
| --- | --- | --- | --- | --- | --- |
| 0 | 16.1 (14.8–17.1) | ×1.0 | 14.0 (12.5–14.5) | 478 (440–481) | 76.5% (75.5–76.5) |
| 0.5 | 30 (29–32) | ×1.9 | 36 (32–37) | 477 (454–487) | 89.4% (88.8–89.7) |
| 1 | 44 (42–47) | ×2.7 | 55 (48–57) | 485 (459–504) | 94.7% (94.5–95.0) |
| 1.5 | 58 (49–61) | ×3.6 | 69 (63–82) | 496 (446–508) | 97.3% (97.1–97.4) |
| 2 | 73 (69–76) | ×4.5 | 80 (77–86) | 503 (475–507) | 98.7% (98.5–98.7) |
| 2.5 | 80 (78–82) | ×5.0 | 96 (88–102) | 499 (496–511) | 99.4% |
| 3 | 97 (92–110) | ×6.0 | 107 (88–108) | 509 (505–516) | 99.8% (99.7–99.8) |
| 0 (repeat) | 16.1 (14.9–16.8) | - | 12.9 (11.9–15.1) | 476 (456–479) | 76.1% (74.9–76.5) |

Accuracy. "Byte-identical" counts how many of 12 outputs matched bias 0 byte-for-byte; repeating bias 0 matches only 8, so wording differences alone do not indicate quality loss:

| Bias | Answer test (/50) | 7 quick checks | Byte-identical to bias 0 (/12) |
| --- | --- | --- | --- |
| 0 | 48 | 7/7 | reference |
| 0.5 | 48 (48–49) | 7/7 | 5 (4–6) |
| 1 | 48 (47–48) | 7/7 | 4 (4–5) |
| 1.5 | 47 (46–48) | 7/7 | 4 (3–5) |
| 2 | 42 (40–43) | 6/7 (6–7) | 4 (2–4) |
| 2.5 | 30 (30–35) | 4/7 (3–5) | 2 (1–3) |
| 3 | 25 (20–27) | 3/7 (2–4) | 1 (0–1) |
| 0 (repeat) | - | 7/7 | 8 (7–9) |

Additional median speeds (tokens/s):

| Bias | Gen after 4K | Gen after 20K | 4K prefill | Gen during answer test |
| --- | --- | --- | --- | --- |
| 0 | 9.5 | 13.0 | 309 | 12.6 |
| 0.5 | 20 | 34 | 343 | 26 |
| 1 | 37 | 48 | 334 | 52 |
| 1.5 | 57 | 62 | 356 | 76 |
| 2 | 85 | 82 | 371 | 93 |
| 2.5 | 96 | 100 | 372 | 99 |
| 3 | 106 | 101 | 363 | 104 |
| 0 (repeat) | 9.4 | 13.0 | 319 | - |

**Scope limits:** Single machine and model. Speedups depend on the baseline hit rate (76.5% here), and the 50-question set covers short exact tasks with thinking off rather than a general benchmark.

</details>

<details>
<summary><b>PROMPIT 260-question benchmark: methodology and full tables</b></summary>

| Item | Detail |
| --- | --- |
| **Harness** | PROMPIT v12.127 (Pep mode, Pro-Strata `strata` provider) in a visible Chrome window; each question sent in a fresh chat |
| **Setup** | Same PC, Qwen3.8-Flash-Next `UD-IQ3_XXS` + MTP draft (no projector); 32K context, KV `q8_0`, 12 threads, 1024 MiB VRAM reserve, temp 0 |
| **Dataset** | 260 seeded, double-verified questions: 200 thinking off (25 × 8 types) and 60 thinking on capped at 1,024 tokens (20 × 3 types). Difficulty calibrated beforehand on a separate 356-question bias-0 run (~70% target); zero post-hoc filtering. |
| **Grading** | Exact match on last `ANSWER:` line (JSON checked field-by-field). Misspelled `ANSWER:` labels still count if the answer is right, and are tallied separately as garbled. |
| **Protocol & stats** | 1 run per level (`0, 1, 1.5, 2, 3, 0`) from a fresh WSL start and engine load; logs audited per answer. Paired question-by-question against the first bias-0 run using an exact sign test. Measured 23 Nov 2026. |

| Bias | Right (/260) | Thinking off (/200) | Thinking on (/60) | Paired vs. bias 0 | No answer | Sec (off) | Sec (on) | Garbled `ANSWER:` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 80.0% | 158 | 50 | reference | 5 | 18.9 | 42 | 0 |
| 1 | 79.2% | 157 | 49 | −0.8 pts (12 lost, 10 gained; *p* = 0.832) | 4 | 10.3 | 16.7 | 4 |
| 1.5 | 78.5% | 157 | 47 | −1.5 pts (13 lost, 9 gained; *p* = 0.523) | 4 | 9.7 | 14.4 | 148 |
| 2 | 72.7% | 143 | 46 | −7.3 pts (27 lost, 8 gained; *p* = 0.002) | 1 | 9.2 | 13.7 | 196 |
| 3 | 26.9% | 51 | 19 | −53.1 pts (140 lost, 2 gained; *p* < 0.001) | 26 | 9.2 | 14.3 | 77 |
| 0 (repeat) | 78.8% | 156 | 49 | −1.2 pts (10 lost, 7 gained; *p* = 0.629) | 6 | 19.8 | 49 | 0 |

Correct answers by category (questions per level in parentheses):

| Question type | 0 | 1 | 1.5 | 2 | 3 | 0 (repeat) |
| --- | --- | --- | --- | --- | --- | --- |
| Multiplication (25) | 18 | 21 | 23 | 18 | 0 | 19 |
| Expressions (25) | 25 | 25 | 25 | 24 | 2 | 24 |
| Word problems (25) | 25 | 25 | 24 | 25 | 7 | 25 |
| Tracking changes (25) | 23 | 23 | 21 | 21 | 6 | 22 |
| Code tracing (25) | 22 | 22 | 20 | 17 | 9 | 21 |
| String tasks (25) | 20 | 18 | 20 | 17 | 13 | 20 |
| Fact in a long list (25) | 16 | 14 | 15 | 14 | 10 | 16 |
| JSON output (25) | 9 | 9 | 9 | 7 | 4 | 9 |
| Word problems, thinking on (20) | 20 | 20 | 20 | 20 | 10 | 20 |
| Code tracing, thinking on (20) | 19 | 19 | 19 | 20 | 9 | 19 |
| Fact in a long list, thinking on (20) | 11 | 10 | 8 | 6 | 0 | 10 |

**Scope limits:** Single run per level (bias 0 repeated shifted 1.2 pts, marking the noise floor). Seconds per answer measure PROMPIT's full end-to-end turn (prefill, thinking, and generation).

</details>

<details>
<summary><b>Why accuracy drops: router analysis &amp; cache-hit illusion</b></summary>

An unreleased logging build compared the 10 experts actually executed against the router's unbiased top-10 picks at every step across the 50-question test (median of 3 runs). *(Above bias 0, earlier biased picks already shift the hidden state, so these numbers track the drop rather than proving a single isolated cause.)*

<p align="center">
  <img src="docs/media/cache-bias-route.svg" alt="Why accuracy drops: router's top choice pushed out rises from 0% at bias 0 to 3.4% at bias 1, 19% at 2, and 44% at 3, tracking accuracy loss closely" width="100%">
</p>

<p align="center">
  <img src="docs/media/cache-bias-learn.svg" alt="Cache learning and the cache-hit illusion: at bias 0 wanted experts in VRAM grow from 47% to 81% across 3,936 swaps; at bias 3 it stalls at 40% to 48% with only 302 swaps despite a 99.8% hit rate" width="100%">
</p>

- **Minor substitutions are cheap; losing the #1 pick isn't:** At bias 1, the router's #1 pick is displaced only `3.4%` of the time (`48/50` accuracy). Past `1.5`, scores fall in lockstep as the #1 pick is pushed out (`9% → 19% → 31% → 44%`).
- **High bias creates a cache-hit illusion:** At bias 3, tokens keep reusing stale cached experts (`302` swaps vs. `3,936` at bias 0), reporting a `99.8%` hit rate while holding just `40%` of what the router actually wants.

Measured with `STRATA_ROUTE_LOG=1` (3 runs/level, 19–20 Nov 2026; decode only):

| Bias | Right (/50) | #1 pushed out | Any changed | Substitute weight | Wanted in VRAM | Cache hit rate | Swapped into VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 48 | 0% | 0% | 0% | 66.4% | 66.4% | 3,936 |
| 0.5 | 48 | 0.3% (0.2–0.3%) | 87% | 13% | 64.9% | 86.0% | 3,936 |
| 1 | 48 (47–48) | 3.4% | 94% | 19% | 62.3% | 94.8% | 3,257 (3,257–3,267) |
| 1.5 | 46 (45–46) | 9.2% (9.2–9.4%) | 98% | 24% | 58.3% | 98.0% | 2,398 (2,381–2,398) |
| 2 | 41 (41–44) | 19% (19–20%) | 99% | 29% | 52.0% | 99.2% | 1,478 (1,478–1,490) |
| 2.5 | 32 (30–32) | 31% (31–32%) | 99.7% | 33% | 45.8% | 99.7% | 766 (766–777) |
| 3 | 24 (20–24) | 44% | 99.8% | 38% | 40.3% | 99.8% | 302 (302–339) |

</details>

<details>
<summary><b>Cache bias with less VRAM (16 / 12 / 8 / 6 GB), WSL2 RAM &amp; NVIDIA power settings</b></summary>

Same RTX 3080, RAM, and SSD, capping usable VRAM to 16, 12, and 8 GB (median of 3 runs; 6 GB loads at 32K with `--kv q4_0` and no MTP at `6.1 tok/s`; 4 GB cannot hold QFN's dense weights):

<p align="center">
  <img src="docs/media/vram-speed.svg" alt="Generation speed by VRAM cap (20, 16, 12, and 8 GB): bias 1 speeds up every tier from 1.8x on 8 GB to 2.9x on 16 GB" width="100%">
</p>

- **Accuracy cliff stays put:** Every VRAM tier scores `45–49/50` through bias `1.5`, then drops to `40–44` at `2.0` and `13–22` at `3.0`.
- **WSL2 RAM (16 GB vs. 14 GB):** `+4%` short-prompt gen (`+14%` after 30K at bias 1); at 18 GB Windows dropped below 3 GB free and the memory guard aborted.
- **NVIDIA "Prefer maximum performance":** No benefit (`2–4%` slower over 2 runs; clocks still dipped below 1500 MHz in 35–52% of samples).

**16 GB** (medians, min–max of 3 runs, tokens/s):

| Bias | Short-prompt gen | vs. bias 0 | Gen after 30K | 20K prefill | Cache hit rate | Right (/50) | 7 checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 13.4 (13.3–13.9) | ×1.0 | 11.3 (10.6–11.4) | 443 (441–451) | 71.3% (70.4–71.8) | 48 | 7/7 |
| 0.5 | 25 (23–26) | ×1.9 | 27 (24–28) | 452 (451–464) | 85.8% (85.1–86.2) | 49 | 7/7 |
| 1 | 39 (37–40) | ×2.9 | 41 (40–44) | 473 (458–484) | 92.9% (92.1–92.9) | 48 | 7/7 |
| 1.5 | 52 (49–53) | ×3.9 | 61 (59–62) | 493 (461–496) | 96.2% (96.1–96.3) | 49 (47–49) | 7/7 (6–7) |
| 2 | 66 (64–67) | ×4.9 | 77 (76–78) | 485 (480–488) | 98.1% (97.8–98.1) | 44 (42–44) | 6/7 (5–6) |
| 2.5 | 78 (77–86) | ×5.8 | 95 (87–95) | 485 (482–487) | 99.1% | 32 (29–32) | 6/7 (5–6) |
| 3 | 108 (106–110) | ×8.0 | 102 (99–102) | 477 (470–479) | 99.7% (99.6–99.7) | 22 (22–23) | 4/7 (2–5) |

**12 GB:**

| Bias | Short-prompt gen | vs. bias 0 | Gen after 30K | 20K prefill | Cache hit rate | Right (/50) | 7 checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 9.5 (9.4–10.0) | ×1.0 | 7.2 (7.2–7.5) | 418 (405–425) | 59.8% (58.9–60.3) | 48 | 7/7 |
| 0.5 | 15.9 (15.3–16.4) | ×1.7 | 13.9 (13.7–14.4) | 431 (418–433) | 76.4% (75.8–76.5) | 49 (48–49) | 7/7 |
| 1 | 25 (24–25) | ×2.6 | 28 (27–28) | 426 (416–426) | 86.5% (85.7–86.6) | 47 (45–47) | 7/7 |
| 1.5 | 35 (34–36) | ×3.7 | 39 (38–43) | 420 (415–436) | 92.1% (91.7–92.1) | 45 (45–46) | 7/7 |
| 2 | 47 (46–48) | ×5.0 | 57 (54–58) | 448 (432–457) | 95.4% (95.0–95.5) | 40 | 6/7 (6–7) |
| 2.5 | 61 (59–62) | ×6.4 | 76 (75–79) | 449 (448–450) | 97.7% (97.5–97.8) | 24 (24–29) | 3/7 |
| 3 | 102 (88–106) | ×10.7 | 85 (84–87) | 448 (396–459) | 99.1% (98.9–99.2) | 18 (16–18) | 2/7 (2–3) |

**8 GB:**

| Bias | Short-prompt gen | vs. bias 0 | Gen after 30K | 20K prefill | Cache hit rate | Right (/50) | 7 checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 6.4 (6.4–6.5) | ×1.0 | 4.7 (4.6–4.8) | 209 (199–216) | 38.5% (36.8–39.0) | 48 | 7/7 |
| 0.5 | 8.9 (8.6–8.9) | ×1.4 | 6.8 (6.8–6.9) | 214 (204–215) | 53.4% (51.3–53.6) | 47 | 7/7 |
| 1 | 11.7 (11.3–12.2) | ×1.8 | 9.5 (8.8–9.8) | 215 (206–216) | 64.4% (62.1–64.7) | 48 (47–48) | 7/7 |
| 1.5 | 15.4 (13.5–15.6) | ×2.4 | 12.8 (12.6–13.4) | 213 (202–214) | 72.5% (68.6–72.5) | 46 | 7/7 |
| 2 | 18.9 (17.5–19.0) | ×3.0 | 16.6 (14.3–16.7) | 213 (206–216) | 77.8% (75.1–77.8) | 43 (43–44) | 6/7 (5–7) |
| 2.5 | 23 (21–23) | ×3.6 | 22 (21–23) | 217 (205–218) | 82.4% (79.3–82.5) | 35 (34–35) | 4/7 (3–5) |
| 3 | 28 (24–30) | ×4.3 | 28 (24–31) | 211 (207–215) | 85.4% (82.8–85.9) | 13 (13–18) | 3/7 |

</details>

## Model fully in VRAM: Pro-Strata vs. llama.cpp

When the entire model fits on the GPU (Qwen3.6-35B-A3B `UD-IQ3_XXS`), `strata-poly` runs **44% faster** than `llama.cpp` while using **~18% less energy per token** (median of 3 runs).

<p align="center">
  <img src="docs/media/fits-vram.svg" alt="Model fully in VRAM: Pro-Strata 179.4 tok/s (+44% faster, 1.54 J/tok) vs llama.cpp 124.5 tok/s in WSL and 124.8 on Windows (1.84-1.87 J/tok)" width="100%">
</p>

<details>
<summary><b>In-VRAM comparison: methodology and run-by-run data</b></summary>

Unsloth Qwen3.6-35B-A3B `UD-IQ3_XXS` (all 10,496 routed experts in VRAM). Pro-Strata used `--max-context 16384 --threads 12`; `llama.cpp` 1.0.0 (build 12359) used `-ngl 99 -c 16384`. Identical prompt, temp 0, seed 1, thinking off; back-to-back 512-token outputs for 3 minutes, starting after cooling to 45 °C. Board power and temperature polled via `nvidia-smi` every 100 ms (not wall power). Tested 19–20 Nov 2026.

| Engine | Date | Gen (tok/s) | Mean power | Peak temp | Peak fan | Energy / tok | 512-tok replies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pro-Strata (`strata-poly`), WSL | 19 Nov | 179.4 | 277 W | 75 °C | 100% | 1.54 J | 63 |
| Pro-Strata (`strata-poly`), WSL | 20 Nov | 178.4 | 276 W | 82 °C | 88% | 1.55 J | 63 |
| Pro-Strata (`strata-poly`), WSL | 20 Nov | 180.0 | 277 W | 82 °C | 87% | 1.54 J | 63 |
| llama.cpp 1.0.0, WSL | 19 Nov | 124.5 | 232 W | 71 °C | 91% | 1.86 J | 44 |
| llama.cpp 1.0.0, WSL | 20 Nov | 124.3 | 234 W | 79 °C | 74% | 1.88 J | 44 |
| llama.cpp 1.0.0, WSL | 20 Nov | 125.7 | 235 W | 79 °C | 74% | 1.87 J | 44 |
| llama.cpp 1.0.0, Windows | 19 Nov | 122.3 | 228 W | 71 °C | 91% | 1.86 J | 43 |
| llama.cpp 1.0.0, Windows | 19 Nov | 124.8 | 230 W | 71 °C | 93% | 1.84 J | 44 |
| llama.cpp 1.0.0, Windows | 20 Nov | 126.3 | 232 W | 80 °C | 77% | 1.84 J | 45 |

</details>

## What's new in v0.1.02

- **Qwen4-35B-A3B (`qwen4exp`) full release support (`strata`):** End-to-end PC (`UD-Q4_K_XL`, `UD-Q8_K_XL`) and Steam Deck (`UD-IQ3_XXS`, `UD-IQ4_XS`) support with Vision (`mmproj`), automatic embedded `blk.40.*` MTP extraction, zero-loss fused INT8 MoE prefill (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`), and `G = 8` Tensor Core QSA attention.
- **General chat-reader TEXT MODE (`unbiased-strata`):** Whenever a model writes a malformed native tool call the reader cannot follow, the front end latches into text mode and streams every remaining piece live as content (keeping timings flowing, preserving already-streamed tool calls, zero 500 throws, across every template and model).
- **QFN 80B & Windows WDDM prefill overhaul (`strata` + `strata-poly`):** 32K single-chunk auto prefill, `direct_bo` scatter-accumulate (`1.56–3.12 GiB` VRAM saved), Windows WDDM VidMm demotion guard, and commit-safe auto RAM complement expansion (up to `8 GiB` Windows / `12 GiB` Linux).
- **Steam Deck `gfx1033` HIP & Inkling 2 improvements:** Wave32 DP4A grouped MoE kernels, Inkling 2 DSpark verify fast path, and resilient Inkling read-only tool-call recovery.

<details>
<summary><b>Technical optimization &amp; test-suite breakdown (v0.1.02)</b></summary>

- **Qwen4-35B & QFN 80B CUDA kernels (`strata`):**
  - Native fused INT8 Tensor Core MoE prefill templated on `(2048, 512)` and `(2560, 640)` with zero-spill 4-thread-per-row double-buffered `Q4_K`/`Q5_K`/`Q6_K` decode, `Q8_0` decode, and `direct_bo` scatter-accumulate (eliminating `m.Dm`, host grouping, gather, dequant, and `moe_combine`).
  - Templated `G = 8` / `G = 12` `sm_80+` QSA prompt attention (`prompt_attn_f16v2_kernel` 3.44× faster / bit-exact; `prompt_attn_q4v3_kernel` 1.22× faster), prefill cache-bias routing (`STRATA_PF_ROUTE_PRIOR`), and 48× faster vision batch-embedding (`338 ms → 7 ms` @ 29K).
  - Windows WDDM VidMm reserve guard (`clamp(total_vram / 8, 2048, 2560)` MiB on `>= 15 GiB` cards, overridable via `--vram-reserve-mib N` or `STRATA_WDDM_CUDA_RESERVE_MIB`), `LendBackup` pre-warming, and `STRATA_AUTO_RAM_BUDGET` (`8 GiB` Windows WDDM-safe cap / `12 GiB` Linux, `6 GiB` RAM/commit headroom).
- **Partial-VRAM, Wave32 DP4A & Inkling 2 (`strata-poly` + `unbiased-strata`):**
  - Default-on CUDA `STRATA_SLOTS_WARP`, host-grouped `MmvqSlotsGrouped` expert deduplication on CUDA + Wave32 DP4A HIP (16-lane sub-warp down projections), per-layer `moe_card` CUDA/HIP graph replay, and Inkling 2 DSpark `n = 8..16` BF16/MMQ + `fused_ctrl` fast path.
  - Marked upstream copy `frontend/llama-vocab.cpp` keeps `third_party/llama.cpp` 100% clean upstream (`upstream_copy_test` checks all 10 files).
  - General TEXT MODE (`frontend/server-task.cpp`, `frontend/chat.cpp`, `frontend/parse_drop_log.hpp`, verified by `chat_text_mode_test`) plus Inkling unmatched-block and bare read-only tool recovery (`chat_inkling_test`).
- **Verification suites (0 failures):**
  - **Windows CUDA (24/24 PASS):** `chat_text_mode_test`, `chat_inkling_test`, `parse_drop_log_test` (40/40), `server_task_copy_test`, `upstream_copy_test` (10 files), `route_test` (291/291), `pack_test`, `mtp_test`, `model_family_test`, `arch_defaults_test`, `ple_reader_test --selftest`, `prompt_timing_test` (11/11), `qsa_prompt_attn_parity`, `gr_upmix_parity`, `native_grouped_parity`, `gdn_rec_parity`, `poly_kv_rules_test`, `poly_tight_test`, `prefill_fused_iq_test` (all IQ pairs + all 5 Qwen4 `2048×512` pairs).
  - **Steam Deck `gfx1033` HIP (12/12 PASS):** `pack_test`, `mtp_test`, `model_family_test`, `route_test` (290/290), `arch_defaults_test`, `ple_reader_test --selftest`, `prompt_timing_test`, `chat_text_mode_test`, `chat_inkling_test`, `parse_drop_log_test`, `server_task_copy_test`, `upstream_copy_test` (10 files).

</details>

## Build

```bash
git submodule update --init
make build      # NVIDIA: build/bin/{strata,strata-poly,strata-dsv41,libstrata_kq.so,unbiased-strata,strata-pack,strata-mtp}
make frontend   # Front end only (no GPU toolkit needed)
make test       # Front-end C++ tests (no GPU needed)
```

<details>
<summary><b>AMD (HIP) build for the Steam Deck</b></summary>

Set `R` to your ROCm SDK root (the Steam Deck uses AMD's ROCm 10.2 "TheRock" SDK):

```bash
R=/path/to/rocm-sdk
export ROCM_PATH=$R HIP_PATH=$R HIP_PLATFORM=amd HIP_DEVICE_LIB_PATH=$R/lib/llvm/amdgcn/bitcode
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1033 \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_C_COMPILER=$R/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=$R/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R -DCMAKE_PREFIX_PATH=$R -Dhip_DIR=$R/lib/cmake/hip -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_PREFILL_MMQ=ON \
  -DSTRATA_BUILD_DSV41=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build build-hip --target strata strata-poly unbiased-strata
```

On the Steam Deck, launch with `AMD_OPT_FLUSH=0 HSA_ENABLE_SDMA=0` ([details](https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/AMD_HIP.md)).

</details>

<a name="one-engine-for-every-model"></a>
<a name="the-engine-follows-the-model-file"></a>

## Automatic engine selection

Point the front end at `strata-poly` and any GGUF; it inspects the file and picks the right engine automatically. Supported models run on `strata-poly`, while Qwen4-35B-A3B and Qwen3.8-Flash-Next 80B (`qwen4exp`) route to the `strata` binary in the same folder and configure themselves on first run.

<details>
<summary><b>What the front end handles automatically for <code>strata</code></b></summary>

| Step | Behavior |
| --- | --- |
| **Pack** | Runs `strata-pack` on first use into `~/.cache/pro-strata/packs/` and only rebuilds if the model file changes (~9 s, 1.4 GB on Steam Deck). |
| **Expert profile** | Loads the matching shape profile from `data/`. |
| **Flag translation** | Translates `strata-poly` flags and logs any dropped ones (`--kv q8_0` → `int8`, `--lookup 0` disables repeat guesses, `--cache-bias F` → `STRATA_ROUTE_PRIOR=F`; `--tail-skip`, `--vram-reserve-mib`, and `--resident-budget-gib` pass through). |
| **Vision** | Passes `--vision` automatically when `--mmproj` is provided. |
| **Memory sizing** | Maps experts from the GGUF when RAM is tight and sizes the cache to free VRAM (leaving `1,200 MiB` free on shared-memory GPUs and `clamp(total_vram / 8, 2048, 2560)` MiB on ≥15 GiB Windows WDDM CUDA GPUs to prevent silent VidMm demotion; explicit `--vram-reserve-mib N` or `STRATA_WDDM_CUDA_RESERVE_MIB` overrides). On high-RAM hosts, the default `2 GiB` disk RAM budget auto-expands up to `8 GiB` on Windows (`12 GiB` on Linux) when ≥6 GiB RAM and ≥6 GiB commit stay free (`STRATA_AUTO_RAM_BUDGET=0` opts out); integrated APUs keep the complement and refill ring pageable to save GTT. Prints each choice as `strata auto:`, respects explicit overrides, and can be disabled with `--no-auto-setup`. |
| **MTP draft layer** | Automatically extracts embedded `blk.40.*` MTP from Qwen4-35B-A3B trunk GGUFs (no `--draft-model` required), or extracts standalone `--draft-model` GGUFs (e.g. `mtp-Qwen4-35B-A3B-Q8_0.gguf`, `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`) via `strata-mtp` on first use and passes `--mtp --spec 3 --spec-min-p 0.5`. Disable with `--no-draft`. |

</details>

## Tight memory mode

`--tight auto|on|off` (for `strata-poly`) helps low-memory setups where system RAM cannot hold all offloaded experts, such as 4 GB VRAM + 10 GB RAM running a 12.6 GB model.

- **What it does:** Disables speculative guesses and expert swaps, processes prompts in smaller batches without borrowing from the expert cache, and maps off-GPU experts in RAM if they fit (otherwise pins the hottest ones while leaving 2 GiB free).
- **When it triggers:** `auto` evaluates memory before loading, stays off on integrated GPUs like the Steam Deck, and never overrides explicit flags.

## Licence & credits

| Item | Link |
| --- | --- |
| **Licence** | MIT ([LICENSE](https://github.com/Noriel-cb/Pro-Strata/blob/main/LICENSE)) |
| **Security & responsible use** | [SECURITY.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/SECURITY.md) (48-hour minimum private disclosure) |
| **Credits & third-party notices** | [ACKNOWLEDGEMENTS.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/ACKNOWLEDGEMENTS.md) |
| **Upstream contributors** | [CONTRIBUTORS.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/CONTRIBUTORS.md) |
| **Model weights** | Not included in this repo; each retains its own licence. |
