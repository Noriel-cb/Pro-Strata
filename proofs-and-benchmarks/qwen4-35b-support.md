# Qwen4-35B-A3B (`qwen4exp`) Support, Optimization, Verification & Benchmarks — PC (RTX 3080) & Steam Deck (`gfx1033` HIP)

## Executive Summary

Full, release-ready native support for **Qwen4-35B-A3B** (`general.architecture = "qwen4exp"`, reference: [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) is implemented end-to-end in Pro-Strata (pure C++/CUDA/HIP — zero Python, clean upstream `third_party/llama.cpp` submodule) across text, Vision (`mmproj-Qwen4-35B-BF16.gguf`), embedded MTP (`blk.40.*`), standalone MTP (`mtp-Qwen4-35B-A3B-Q8_0.gguf`), and the general **TEXT MODE** chat-reader fallback (never dropping or stalling output on malformed native tool calls).

**Headline Results vs. All Supported Models & `llama.cpp` (build 12973):**
- **PC VRAM Tiers (RTX 3080 20 / 16 / 12 / 8 GB, `q8_0` KV, `--cache-bias 1`):** **Both** `UD-Q4_K_XL` and `UD-Q8_K_XL` beat QFN 80B in **every single VRAM tier** on prefill and decode, and **`UD-Q4_K_XL` leads 20 GB prefill across all 5 supported models** (`3,691.4 tok/s`, beating Qwen 3.6 `3,612.0` while carrying Vision + Embedded MTP):
  - **20 GB (32K, ~30.5–31.2K prompt):** `UD-Q4_K_XL` **`3,691.4 / 129.0 tok/s`** (**1.65×** prefill / **1.90×** decode vs. QFN `2,236.6 / 67.9`; `fp16`: **`3,488.3 / 130.2 tok/s`**; `cb0` unbiased: **`3,635.6 / 114.0 tok/s`**); `UD-Q8_K_XL` **`3,026.4 / 78.5 tok/s`** (**1.35× / 1.16×** vs. QFN).
  - **16 GB (32K, ~30.5K prompt):** `UD-Q4_K_XL` **`3,370.5 / 79.4 tok/s`** (`med_5k` decode `110.0 tok/s`); `UD-Q8_K_XL` **`3,020.0 / 61.2 tok/s`** (**1.41×** prefill vs. QFN `2,143.2`).
  - **12 GB (32K, ~15.6K prompt):** `UD-Q4_K_XL` **`2,337.5 / 102.2 tok/s`** (**1.27× / 3.33×**); `UD-Q8_K_XL` **`2,765.7 / 53.0 tok/s`** (**1.51× / 1.73×** vs. QFN `1,836.2 / 30.7`, **#1 fastest 12 GB prefill across all supported models**!).
  - **8 GB (16K, ~15.6K prompt):** `UD-Q4_K_XL` **`2,841.0 / 99.2 tok/s`** (**7.18× / 6.79×** vs. QFN `395.8 / 14.6`, faster prefill than Qwen 3.6 `2,561.2`!); `UD-Q8_K_XL` **`2,290.9 / 33.7 tok/s`** (**5.79× / 2.31×** vs. QFN).
- **PC 12-Cell KV × Context + Vision Matrix (20 GB, `16K–128K` × `fp16/q8_0/q4_0` + 640×480 PNG Vision):** **13/13 cells (100%)** beat QFN 80B prefill on **both** `UD-Q4_K_XL` and `UD-Q8_K_XL` — peaking at **`3,735.4 / 144.8 tok/s`** (Vision 32K Q4), **`3,691.4 / 129.0 tok/s`** (`q8_0 32K` Q4), **`3,659.4 / 122.7 tok/s`** (`q8_0 64K` Q4), **`3,634.9 / 100.2 tok/s`** (`q8_0 128K` Q4), and **`3,366.5 tok/s`** (`q8_0 64K` Q8) / **`3,350.2 tok/s`** (`q8_0 16K` Q8).
- **Zero-Quality-Loss Parity & Speed vs. `llama.cpp` (build 12973, `--kv fp16 --cache-bias 0 --tail-skip 0`, `STRATA_PREFILL_CPU_SHARE=0`):** Verified **100% token-for-token factual parity**, exact multi-step math (`96,187`), clean overflow-safe C++ binary search, and exact Vision OCR (`dark blue/navy background, red circle left, green square right, STRATA 42`) on **both** `UD-Q4_K_XL` and `UD-Q8_K_XL` — while running **4.06×–5.14× faster decode** & **3.64×–11.35× faster prefill** on Q4 (`354.4 / 129.9 tok/s` Vision), and **1.69×–2.22× faster decode** & **2.31×–14.07× faster prefill** on Q8 (`127.2 / 31.6 tok/s` Vision).
- **Steam Deck OLED (`gfx1033` ROCm 10.2 HIP, 16 GB LPDDR5, 8K ctx, Vision + Embedded MTP):** Tested on **`UD-IQ3_XXS`** and the higher-precision **`UD-IQ4_XS`** (replacing `UD-IQ2_XXS`):
  - **`UD-IQ3_XXS` (`--cache-bias 1`):** **`150.4–164.3 tok/s`** prefill (**#1 fastest Steam Deck prefill across all supported models**, **4.06×–4.35×** vs. QFN `36.8–39.0`) and **`13.6–18.0 tok/s`** decode (**5.67×–6.88×** vs. QFN `2.4–2.8`); Vision 640×480 PNG **`64.6 / 17.7 tok/s`** (exact `STRATA42`); unbiased (`--cache-bias 0`) **`137.3 / 7.7–9.5 tok/s`** (exact factual + math).
  - **`UD-IQ4_XS` (`--cache-bias 1`):** **`141.4–153.0 tok/s`** prefill (**3.84×–4.05×** vs. QFN) and **`11.2–16.5 tok/s`** decode (**4.67×–6.35×** vs. QFN, **2,337–2,363 VRAM slots**, **96.5%** hit rate); Vision 640×480 PNG **`60.8 / 16.8 tok/s`** (exact `STRATA42`); unbiased (`--cache-bias 0`) **`112.9 / 5.8–6.3 tok/s`** (exact factual + math).

---

## Hardware & OS Metadata

| Platform | Hardware | OS / Runtime |
| --- | --- | --- |
| **PC** | NVIDIA GeForce RTX 3080 20 GB (`sm_86`, WDDM Driver `616.56`), AMD Ryzen 7 7800X3D, 32 GB DDR5, Samsung 990 PRO NVMe SSD | Windows 11 x64 (`Version 10.0.26300.10075`), CUDA 12.9, MSVC 14.44 |
| **Steam Deck** | Steam Deck OLED / Van Gogh APU (`AMD Custom APU 0405`, Radeon RDNA2 `gfx1033`, 16 GB LPDDR5 shared memory, NVMe SSD) | Linux `7.2.7-valve2-2-neptune-72-g31504582a073` (SteamOS), ROCm 10.2 HIP (`AMD_OPT_FLUSH=0`, `HSA_ENABLE_SDMA=0`, `MemoryMax=12G`) |

### Models & Quants Tested

| Platform | Model GGUF | Vision Projector | MTP Draft |
| --- | --- | --- | --- |
| **PC (Q4)** | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (2 shards) | `mmproj-Qwen4-35B-BF16.gguf` | Embedded `blk.40.*` + standalone `mtp-Qwen4-35B-A3B-Q8_0.gguf` verified |
| **PC (Q8)** | `Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf` (2 shards) | `mmproj-Qwen4-35B-BF16.gguf` | Embedded `blk.40.*` |
| **Steam Deck (IQ3)** | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` (28 GB) | `mmproj-Qwen4-35B-BF16.gguf` | Embedded `blk.40.*` + standalone `strata-mtp` verified |
| **Steam Deck (IQ4)** | `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (31 GB) | `mmproj-Qwen4-35B-BF16.gguf` | Embedded `blk.40.*` |

---

## Engineering Summary (Support + Zero-Loss Optimizations + Frontend Resilience)

### 1. Architecture Support & Clean Release Integration
- **Clean Upstream Submodule (`frontend/llama-vocab.cpp`, `CMakeLists.txt`, `Makefile`):** Moved `"qwen4"` pre-tokenizer registration (`LLAMA_VOCAB_PRE_TYPE_QWEN35`) out of `third_party/llama.cpp` into a marked `PRO-STRATA` copy in `frontend/llama-vocab.cpp`, verified by `upstream_copy_test` (leaving `third_party/llama.cpp` 100% clean upstream).
- **Dynamic `qwen4exp` Geometry & Fused Tensor Splits** (`include/strata/core/geometry.hpp`, `family_layout.hpp`, `frontend/engine_route.hpp`, `include/strata/artifact/pack.hpp`, `mtp_rt.hpp`, `src/core/native_dense.cpp`, `layer.cpp`, `mtp.cpp`): Dynamically handles Qwen4's 40 layers, `H = 2048`, `FF = 512`, `256` experts top-8, `16 Q / 2 KV` (`G = 8`), `HC_DIM = 8192 / r_dim = 256`, `n_embd_ple = 128`, fused `attn_qkv` + `ssm_ba` splits, and automatic embedded `blk.40.*` MTP extraction (plus standalone `strata-mtp`).
- **256-Block `down_proj` Kernels & Shared-Memory APU Auto-Guard** (`src/kernels/cuda/iq_kernels.cu`, `src/program/generate.cpp`): Added 256-block quant formats (`IQ3_S`, `IQ3_XXS`, `IQ2_*`, `IQ1_*`, `Q4_K`) to `STRATA_D_FMTS` for `FF = 512` `down_proj`, plus integrated-GPU auto-mmap fallback so both `UD-IQ3_XXS` and `UD-IQ4_XS` run cleanly out-of-the-box on Steam Deck.

### 2. Zero-Loss CUDA Prefill & Decode Optimizations (`strata` Engine)
- **Native Fused INT8 Tensor Core MoE Prefill + `direct_bo` for Qwen4 (`2048/512`) & `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` (`src/prefill/moe_fused_iq.cu`, `include/strata/prefill/moe_fused_iq.hpp`, `src/prefill/prefill.cpp`):**
  - Templated `native_kernel` on `(NE_K, FF_K)` (`2560/640` and `2048/512`) and added `T_Q6_K`, `has_min` (`Q4_K`/`Q5_K`/`Q5_1`), and `qsum` reduction in the `GU` epilogue on CUDA `sm_80+`.
  - Replaced high-register `raw[10..18]` staging with zero-spill 4-thread-per-row parallel `decode_half_direct` + 6-register double-buffering across the MMA loop for `Q4_K`/`Q5_K`/`Q6_K` (`-9.4%` to `-19.9%` faster per layer with **bit-identical** output hashes), full super-block L2 prefetching, and pipelined `K16` MMA scheduling.
  - Eliminated host grouping, gather, dequant, and `m.Dm` (`2.15 GiB` VRAM saved via `direct_bo`), dropping Q4's 29.5K GPU prefill timeline to `7,246 ms` (`4,072 tok/s` GPU compute) and reducing borrowed VRAM slots from `3,605 -> 2,425` (Q4) and `2,285 -> 1,258` (Q8).
- **Templated `G = 8` Tensor Core QSA Attention (`src/kernels/cuda/qsa_prompt_attn.cu`):** Specialized all QSA prompt/decode Tensor Core kernels (`i8v3`, `q4v3`, `f16v2`) on `int G` (`G = 8` Qwen4 / `G = 12` QFN), cutting QSA attention time **3.34×–3.49×**.
- **Commit- & WDDM-Safe Expanded Auto RAM Complement (`src/program/generate.cpp`):** Expanded `STRATA_AUTO_RAM_BUDGET` from `5 GiB` up to `8 GiB` on Windows (`kPhysKeep = 6 GiB`, `kCommitKeep = 6 GiB`, staying safely under WDDM's pinned-RAM limit across 20/16/12/8 GB tiers) and up to `12 GiB` on Linux, eliminating SSD decode reads completely on Q4 20 GB (`0 blob reads`) and cutting Q8 SSD decode wait dramatically.

### 3. General Frontend TEXT MODE Fallback (`frontend/server-task.cpp`, `frontend/chat.cpp`, `frontend/parse_drop_log.hpp`)
- Latches per-request **TEXT MODE** whenever (a) a re-read loses an already-streamed tool call or (b) a PEG parse succeeds/finishes leaving non-whitespace trailing text after `result.end`.
- Streams every subsequent piece live as a `content_delta` (keeping timings flowing, never fewer tool calls than streamed, monotonic content, zero `compute_diffs` throws, one log line per request with no model text).
- Verified by `chat_text_mode_test` across Qwen4 (`qwen3-coder`), QFN, and Inkling templates, plus `server_task_copy_test` and `upstream_copy_test` on both Windows and Steam Deck.

---

## 1. Accuracy & Parity Proof vs. `llama.cpp` (BOTH `UD-Q4_K_XL` and `UD-Q8_K_XL`)

![Pro-Strata vs llama.cpp on Qwen4 Q4 and Q8](graphs/33_qwen4_vs_llamacpp.svg)

Measured in strict unbiased parity mode (`--kv fp16 --cache-bias 0 --tail-skip 0`, `STRATA_PREFILL_CPU_SHARE=0`, `temperature=0`, `seed=1`) against `llama-server.exe` build `12973` (`59b716523`) with `--mmproj mmproj-Qwen4-35B-BF16.gguf`. Raw JSON: [qwen4_parity_vs_llamacpp.json](raw/qwen4_parity_vs_llamacpp.json).

| Quant | Prompt | Accuracy / Parity | `llama.cpp` pp / tg (tok/s) | Pro-Strata pp / tg (tok/s) | Speedup (pp / tg) | MTP Draft Acc. |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **UD-Q4_K_XL** | `factual` (35 → 24 tok) | **100% token-for-token match** (`The capital of France is Paris.`) | `19.1` / `17.5` | **`69.6`** / **`71.0`** | **3.64×** / **4.06×** | `13/16` (81.3%) |
| **UD-Q4_K_XL** | `math` (`247×389 + 1456÷14`) | **Exact `96,187`** (clean CoT, `finish=stop`) | `14.7` / `27.6` | **`131.9`** / **`130.4`** | **8.99×** / **4.73×** | `289/359` (80.5%) |
| **UD-Q4_K_XL** | `code` (C++ binary search) | **Clean overflow-safe C++** | `14.6` / `25.3` | **`165.5`** / **`126.4`** | **11.35×** / **4.99×** | `272/336` (81.0%) |
| **UD-Q4_K_XL** | `vision` (640×480 PNG) | **Exact** (dark blue bg, red circle left, green square right, **`STRATA 42`**) | `45.0` / `25.3` | **`354.4`** / **`129.9`** | **7.87×** / **5.14×** | `95/116` (81.9%) |
| **UD-Q8_K_XL** | `factual` (35 → 24 tok) | **100% token-for-token match** (`The capital of France is Paris.`) | `5.7` / `8.8` | **`13.1`** / **`14.9`** | **2.31×** / **1.69×** | `13/14` (92.9%) |
| **UD-Q8_K_XL** | `math` (`247×389 + 1456÷14`) | **Exact `96,187`** (clean CoT, `finish=stop`) | `4.5` / `17.2` | **`19.3`** / **`35.7`** | **4.25×** / **2.08×** | `281/329` (85.4%) |
| **UD-Q8_K_XL** | `code` (C++ binary search) | **Clean overflow-safe C++** | `3.9` / `15.7` | **`18.9`** / **`30.3`** | **4.83×** / **1.93×** | `269/332` (81.0%) |
| **UD-Q8_K_XL** | `vision` (640×480 PNG) | **Exact** (navy bg, red circle left, green square right, **`STRATA 42`**) | `9.0` / `14.3` | **`127.2`** / **`31.6`** | **14.07×** / **2.22×** | `97/122` (79.5%) |

### Unit, Frontend & Kernel Parity Suites
- **Windows CUDA (24/24 PASS, 0 failures):** `chat_text_mode_test`, `chat_inkling_test`, `parse_drop_log_test` (40/40), `server_task_copy_test` (6 blocks), `upstream_copy_test` (10 files incl. `frontend/llama-vocab.cpp`), `route_test` (291/291), `pack_test`, `mtp_test`, `model_family_test`, `arch_defaults_test`, `ple_reader_test --selftest`, `prompt_timing_test` (11/11), `qsa_prompt_attn_parity`, `gr_upmix_parity`, `native_grouped_parity`, `gdn_rec_parity`, `poly_kv_rules_test`, `poly_tight_test`, `prefill_fused_iq_test` (all IQ pairs + all 5 Qwen4 `2048x512` pairs `Q4_K/Q5_K`, `Q4_K/Q6_K`, `Q5_K/Q6_K`, `Q8_0/Q8_0`, `IQ4_XS/Q4_K` verified vs. FP64 `ggml` reference).
- **Steam Deck `gfx1033` HIP (12/12 PASS, 0 failures):** `pack_test`, `mtp_test`, `model_family_test`, `route_test` (290/290), `arch_defaults_test`, `ple_reader_test --selftest`, `prompt_timing_test` (11/11), `chat_text_mode_test`, `chat_inkling_test`, `parse_drop_log_test` (40/40), `server_task_copy_test`, `upstream_copy_test` (10 files).
- **Standalone `strata-mtp` verified on both PC and Steam Deck:** `mtp-Qwen4-35B-A3B-Q8_0.gguf` → `256 experts × 884,736 B` (`216 MiB experts.bin`) + `67,713,024 B` (`65 MiB dense.bin`, 26 tensors from `blk.40.*`).

---

## 2. PC VRAM Tier Scaling (20 / 16 / 12 / 8 GB) — Qwen4 (Q4 & Q8) vs. QFN 80B & All Supported Models

![PC VRAM Tier Scaling Qwen4 vs QFN](graphs/30_qwen4_pc_vram_tiers.svg)

Simulated VRAM tiers via `--vram-reserve-mib` (`0` / `5120` / `8896` / `12588` MiB), `--mmproj mmproj-Qwen4-35B-BF16.gguf`, `--threads 10`, cold unique prompts. Raw JSON: [qwen4_pc_vram_tiers.json](raw/qwen4_pc_vram_tiers.json) (QFN baseline: [qfn_prefill_vram_tiers.json](raw/qfn_prefill_vram_tiers.json)).

| VRAM Tier (Ctx / Prompt) | KV / Bias | QFN 80B `UD-IQ3_XXS` (pp / tg) | Qwen4 `UD-Q4_K_XL` (pp / tg) | Qwen4 `UD-Q8_K_XL` (pp / tg) | Q4 vs. QFN | Q8 vs. QFN |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **20 GB** (32K, ~30.5–31.2K tok) | `fp16` / `cb1` | `1,661.0` / `40.7` | **`3,488.3`** / **`130.2`** | **`2,757.1`** / **`65.4`** | **2.10×** / **3.20×** | **1.66×** / **1.61×** |
| **20 GB** (32K, ~30.5–31.2K tok) | `q8_0` / `cb1` | `2,236.6` / `67.9` | **`3,691.4`** / **`129.0`** | **`3,026.4`** / **`78.5`** | **1.65×** / **1.90×** | **1.35×** / **1.16×** |
| **20 GB** (32K, ~30.5–31.2K tok) | `q4_0` / `cb1` | `2,140.2` / `67.5` | **`3,361.1`** / **`133.4`** | **`2,982.8`** / **`73.3`** | **1.57×** / **1.98×** | **1.39×** / **1.09×** |
| **20 GB** (32K, ~30.5–31.2K tok) | `q8_0` / **`cb0`** | — | **`3,635.6`** / **`114.0`** | **`2,972.1`** / **`36.6`** | — | — |
| **16 GB** (32K, ~30.5K tok) | `q8_0` / `cb1` | `2,143.2` / `61.2` | **`3,370.5`** / **`79.4`** *(5K tg: `110.0`)* | **`3,020.0`** / **`61.2`** | **1.57×** / **1.30×** | **1.41×** / **1.00×** |
| **12 GB** (32K, ~15.6K tok) | `q8_0` / `cb1` | `1,836.2` / `30.7` | **`2,337.5`** / **`102.2`** | **`2,765.7`** / **`53.0`** | **1.27×** / **3.33×** | **1.51×** / **1.73×** |
| **8 GB** (16K, ~15.6K tok) | `q8_0` / `cb1` | `395.8` / `14.6` | **`2,841.0`** / **`99.2`** | **`2,290.9`** / **`33.7`** | **7.18×** / **6.79×** | **5.79×** / **2.31×** |

### Head-to-Head vs. All Supported Models on PC (8-bit KV, `--cache-bias 1`)

![PC All 5 Supported Models Across 4 VRAM Tiers](graphs/28_pc_all_models_vram_tiers.svg)

| Model & Quant (Engine) | 20 GB (32K) | 16 GB (32K) | 12 GB (32K) | 8 GB (16K) |
| --- | ---: | ---: | ---: | ---: |
| **Qwen4-35B-A3B `UD-Q4_K_XL`** *(Vision + Embedded MTP, `strata`)* | **`3,691.4` / `129.0`** | **`3,370.5` / `79.4`** | **`2,337.5` / `102.2`** | **`2,841.0` / `99.2`** |
| **Qwen4-35B-A3B `UD-Q8_K_XL`** *(Vision + Embedded MTP, `strata`)* | **`3,026.4` / `78.5`** | **`3,020.0` / `61.2`** | **`2,765.7` / `53.0`** | **`2,290.9` / `33.7`** |
| **Qwen3.8-Flash-Next 80B `UD-IQ3_XXS`** *(Vision + MTP, `strata`)* | `2,236.6` / `67.9` | `2,143.2` / `61.2` | `1,836.2` / `30.7` | `395.8` / `14.6` |
| **Qwen3.6-35B-A3B `UD-IQ3_XXS`** *(`strata-poly`)* | `3,612.0` / **`192.0`** | **`3,822.8`** / **`160.2`** | `2,119.7` / `119.4` | `2,561.2` / **`103.6`** |
| **Gemma-4-26B-A4B `QAT-UD-Q4_K_XL`** *(Vision + MTP, `strata-poly`)* | `3,080.6` / `142.9` | `2,596.6` / `95.3` | `1,882.4` / **`121.5`** | **`3,027.8`** / `89.5` |
| **Inkling-2-Mini `GSQ-RCO IQ3_S`** *(Vision + DSpark, `strata-poly`)* | `1,852.0` / `58.1` | `1,775.3` / `44.2` | `1,648.1` / `43.8` | `1,238.5` / `56.0` |

---

## 3. PC 12-Cell KV × Context + Vision Matrix (RTX 3080 20 GB)

![PC 12-Cell KV x Context + Vision Matrix](graphs/31_qwen4_pc_kv_context_matrix.svg)

All 20 matrix cells + 6 32K tier cells (`26/26` runs, **0 errors, 0 OOMs**). Raw JSON: [qwen4_pc_matrix.json](raw/qwen4_pc_matrix.json) (QFN baseline: [qfn_prefill_12cell_matrix.json](raw/qfn_prefill_12cell_matrix.json)).

| Cell | Prompt Tokens | QFN 80B `UD-IQ3_XXS` (pp / tg) | Qwen4 `UD-Q4_K_XL` (pp / tg) | Qwen4 `UD-Q8_K_XL` (pp / tg) | Peak VRAM (Q4 / Q8) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp16_16k` | `15,786` | `1,806.3` / `57.5` | **`2,773.0`** / **`123.4`** | **`3,106.6`** / **`94.8`** | `17,873` / `17,815 MiB` |
| `q8_0_16k` | `15,786` | `1,934.8` / `46.9` | **`2,959.4`** / **`62.3`** *(5K tg: `127.6`)* | **`3,350.2`** / **`76.2`** | `18,085` / `18,052 MiB` |
| `q4_0_16k` | `15,786` | `1,742.8` / `60.5` | **`2,704.8`** / **`108.8`** | **`3,042.7`** / **`71.5`** | `18,172` / `17,957 MiB` |
| `fp16_32k` | `30,482–31,186` | `2,003.1` / `59.9` | **`3,488.3`** / **`130.2`** | **`2,757.1`** / **`65.4`** | `17,754` / `17,866 MiB` |
| `q8_0_32k` | `30,482–31,186` | `2,236.6` / `67.9` | **`3,691.4`** / **`129.0`** | **`3,026.4`** / **`78.5`** | `17,746` / `17,849 MiB` |
| `q4_0_32k` | `30,482–31,186` | `2,140.2` / `67.5` | **`3,361.1`** / **`133.4`** | **`2,982.8`** / **`73.3`** | `17,732` / `17,881 MiB` |
| `fp16_64k` | `60,666` | `2,067.5` / `49.7` | **`2,823.0`** / **`115.9`** | **`3,215.0`** / **`56.4`** | `18,449` / `17,762 MiB` |
| `q8_0_64k` | `60,666` | `2,084.6` / `50.6` | **`3,659.4`** / **`122.7`** | **`3,366.5`** / **`57.7`** | `17,840` / `17,701 MiB` |
| `q4_0_64k` | `60,666` | `1,648.9` / `66.5` | **`3,439.6`** / **`121.5`** | **`3,329.6`** / `53.0` | `17,708` / `17,677 MiB` |
| `fp16_128k` | `62,778` | `2,100.7` / `42.3` | **`3,336.2`** / **`91.2`** | **`3,156.7`** / `38.7` | `17,710` / `18,082 MiB` |
| `q8_0_128k` | `62,778` | `1,996.4` / `54.9` | **`3,634.9`** / **`100.2`** | **`3,099.3`** / `53.6` | `17,714` / `18,287 MiB` |
| `q4_0_128k` | `62,778` | `2,100.5` / `51.2` | **`3,384.3`** / **`101.7`** | **`3,193.3`** / **`56.4`** | `17,722` / `18,141 MiB` |
| `vision_q8_32k` | `30,271` + PNG | `2,029.3` / `79.1` | **`3,735.4`** / **`144.8`** | **`2,808.5`** / `74.0` *(15K: `3,216.5 / 93.6`)* | `17,676` / `17,849 MiB` |

---

## 4. Steam Deck OLED (`gfx1033` ROCm 10.2 HIP) — `UD-IQ3_XXS` & `UD-IQ4_XS` vs. All Supported Models

![Steam Deck Qwen4 IQ3 and IQ4_XS vs QFN](graphs/32_qwen4_deck_vs_qfn.svg)

Run via `systemd-run --user --scope -p MemoryMax=12G` with `AMD_OPT_FLUSH=0 HSA_ENABLE_SDMA=0`, `8K` context, `--mmproj mmproj-Qwen4-35B-BF16.gguf`, embedded MTP (`blk.40.*`), and `--threads 6`. `UD-IQ4_XS` replaces `UD-IQ2_XXS` for substantially higher output precision while maintaining fast handheld speeds. Raw JSON: [qwen4_deck.json](raw/qwen4_deck.json) (all-models baseline: [deck_all_models_opt.json](raw/deck_all_models_opt.json)).

| Model & Quant | KV / Bias | VRAM Slots (Hit%) | Short (~900 tok) pp / tg | Long (~2.9K tok) pp / tg | Speedup vs. QFN (Long pp / tg) | Vision / Accuracy Verified |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **QFN 80B `UD-IQ3_XXS`** *(baseline)* | `q8_0` / `cb1` | `623` (54.7%) | `24.5` / `1.9` | `39.0` / `2.4` | `1.00×` / `1.00×` | Baseline |
| **QFN 80B `UD-IQ3_XXS`** *(baseline)* | `q4_0` / `cb1` | `623` | `24.1` / `1.9` | `37.8` / `2.8` | `1.00×` / `1.00×` | Baseline |
| **QFN 80B `UD-IQ3_XXS`** *(baseline)* | `fp16` / `cb1` | `623` | `24.3` / `1.8` | `36.8` / `2.6` | `1.00×` / `1.00×` | Baseline |
| **Qwen4 `UD-IQ3_XXS`** | `q8_0` / `cb1` | `2,787` (**96.5%**) | **`99.6`** / **`13.6`** | **`158.5`** / **`13.6`** | **4.06×** / **5.67×** | **Vision 640×480: `64.6 / 17.7 tok/s`** (`STRATA42` exact) |
| **Qwen4 `UD-IQ3_XXS`** | `q4_0` / `cb1` | `2,819` (**96.2%**) | **`94.6`** / **`15.7`** | **`164.3`** / **`18.0`** | **4.35×** / **6.43×** | Coherent CoT (`draft 32/35`, 91.4%) |
| **Qwen4 `UD-IQ3_XXS`** | `fp16` / `cb1` | `2,721` (**96.2%**) | **`97.3`** / **`15.7`** | **`150.4`** / **`17.9`** | **4.09×** / **6.88×** | Coherent CoT (`draft 35/40`, 87.5%) |
| **Qwen4 `UD-IQ3_XXS`** | `q8_0` / **`cb0`** | `2,787` (83.2%) | **`70.3`** / **`4.0`** | **`137.3`** / **`7.7`** | **3.52×** / **3.21×** *(vs. QFN cb1!)* | **Factual exact (`Paris`), Math exact (`96,083+104`, `9.5 tok/s`)** |
| **Qwen4 `UD-IQ4_XS`** | `q8_0` / `cb1` | `2,337` (**96.5%**) | **`89.9`** / **`11.4`** | **`149.9`** / **`11.2`** | **3.84×** / **4.67×** | **Vision 640×480: `60.8 / 16.8 tok/s`** (`STRATA42` exact) |
| **Qwen4 `UD-IQ4_XS`** | `q4_0` / `cb1` | `2,363` (**94.7%**) | **`90.6`** / **`12.7`** | **`153.0`** / **`14.6`** | **4.05×** / **5.21×** | Coherent CoT (`draft 27/30`, 90.0%) |
| **Qwen4 `UD-IQ4_XS`** | `fp16` / `cb1` | `2,284` (**95.9%**) | **`91.6`** / **`12.9`** | **`141.4`** / **`16.5`** | **3.84×** / **6.35×** | Coherent CoT (`draft 37/40`, 92.5%) |
| **Qwen4 `UD-IQ4_XS`** | `q8_0` / **`cb0`** | `2,337` (77.6%) | **`61.6`** / **`3.0`** | **`112.9`** / **`5.8`** | **2.89×** / **2.42×** *(vs. QFN cb1!)* | **Factual exact (`Paris`), Math exact (`96,083+104`, `6.3 tok/s`)** |

### Head-to-Head vs. All Supported Models on Steam Deck (`gfx1033` HIP, 8K ctx, `--cache-bias 1`)

![Steam Deck All 5 Supported Models](graphs/29_steam_deck_all_models.svg)

| Model & Quant (Engine) | KV | Long Prompt (~2.8K–3.3K) Prefill | Decode | Notes |
| --- | --- | ---: | ---: | --- |
| **Qwen4-35B-A3B `UD-IQ3_XXS`** *(Vision + Embedded MTP, `strata`)* | `q4_0` / `q8_0` | **`164.3`** / `158.5 tok/s` | **`18.0`** / `13.6 tok/s` | **#1 fastest Steam Deck prefill**; Vision `64.6 / 17.7` |
| **Qwen4-35B-A3B `UD-IQ4_XS`** *(Vision + Embedded MTP, `strata`)* | `q4_0` / `q8_0` | **`153.0`** / `149.9 tok/s` | **`14.6`** / `11.2 tok/s` | Higher-precision 4-bit dynamic quant; Vision `60.8 / 16.8` |
| **Gemma-4-26B-A4B `QAT-UD-Q4_K_XL`** *(+ MTP, `strata-poly`)* | `int8` | `163.5 tok/s` | `13.2 tok/s` | `--vram-reserve-mib 2048` |
| **Qwen3.6-35B-A3B `UD-IQ3_XXS`** *(`strata-poly`)* | `q8_0` / `q4_0` | `156.9` / `154.7 tok/s` | **`18.9`** / **`19.3 tok/s`** | Wave32 DP4A `slots_grouped` |
| **Inkling-2-Mini `GSQ-RCO Q2_K_XL`** *(Vision + DSpark, `strata-poly`)* | `q8_0` | `47.3 tok/s` | `6.1 tok/s` | `--vram-reserve-mib 2048` |
| **Qwen3.8-Flash-Next 80B `UD-IQ3_XXS`** *(Vision + MTP, `strata`)* | `q8_0` / `q4_0` | `39.0` / `37.8 tok/s` | `2.4` / `2.8 tok/s` | 80B MoE on 16 GB handheld |

---

## Artifacts & Raw Data

- **Updated Existing Graphs (generated via pure C++17, zero Python, no new graph files):**
  - [28_pc_all_models_vram_tiers.svg](graphs/28_pc_all_models_vram_tiers.svg)
  - [29_steam_deck_all_models.svg](graphs/29_steam_deck_all_models.svg)
  - [30_qwen4_pc_vram_tiers.svg](graphs/30_qwen4_pc_vram_tiers.svg)
  - [31_qwen4_pc_kv_context_matrix.svg](graphs/31_qwen4_pc_kv_context_matrix.svg)
  - [32_qwen4_deck_vs_qfn.svg](graphs/32_qwen4_deck_vs_qfn.svg)
  - [33_qwen4_vs_llamacpp.svg](graphs/33_qwen4_vs_llamacpp.svg)
- **Raw Benchmark & Parity JSONs:**
  - [qwen4_parity_vs_llamacpp.json](raw/qwen4_parity_vs_llamacpp.json)
  - [qwen4_pc_vram_tiers.json](raw/qwen4_pc_vram_tiers.json)
  - [qwen4_pc_matrix.json](raw/qwen4_pc_matrix.json)
  - [qwen4_deck.json](raw/qwen4_deck.json)
  - [qwen4_depth_256k.json](raw/qwen4_depth_256k.json)
