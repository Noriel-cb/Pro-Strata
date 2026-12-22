## What's new

- **Strictly lossless prefill & decode speedups across all supported models (PC & Steam Deck).** Cumulative Rounds 3–8 optimizations across both `strata` and `strata-poly` deliver **`+4.4%` prefill / `+8.9%` decode** geomean across all 28 PC VRAM cells (`20 / 16 / 12 / 8 GB`) and **`+9.6%` decode** across 5K→256K filled contexts on RTX 3080 20 GB vs. `v0.1.02` (with Vision + MTP/DSpark active):
  - **Qwen4-35B-A3B (`strata`):** Reaches **`3,920 / 159.6 tok/s`** on 20 GB (`UD-Q4_K_XL`), holds **`2,941 / 140.5 tok/s`** at 256K filled context, and jumps **`+58%` decode** on 8 GB `UD-Q8_K_XL` (`36.0 → 57.1 tok/s`). On Steam Deck (`gfx1033`), `UD-IQ3_XXS` climbs to **`142.4–195.9 / 15.2–18.1 tok/s`** (`+36% / +25%` PP, `+29%` long TG) and `UD-IQ4_XS` reaches **`125.6–189.3 tok/s`** PP (`1.54×` long PP unbiased).
  - **Qwen3.8-Flash-Next 80B (`strata`):** Gains **`1.14×–1.58×` decode** across every VRAM tier (`90.0 / 84.7 / 55.3 / 28.4 tok/s` at 20 / 16 / 12 / 8 GB) via `sm_80+` `expdec`, Split-K QSA Tensor-Core decode attention, and SMEM IQ codebooks.
  - **Qwen3.6-35B-A3B & Gemma-4-26B-A4B (`strata-poly`):** Eliminated the constrained-tier `whole_layers` starvation cliff (`Qwen3.6 12 GB`: **`1.18×–1.21×` PP / `1.23×–1.28×` TG**; `Gemma-4 16 GB`: **`1.33×` PP / `1.38×` TG**), added 1-pass Tensor-Core SWA decode and reduced `fattn` register pressure (**`+35%` 256K decode** on `Qwen3.6` to `138.6 tok/s`; **`+15%–24%` decode** on `Gemma-4`), and lifted Steam Deck `Gemma-4` long prefill to **`214.8 tok/s`** (`+26%`) and `Qwen3.6` decode to **`21.7 tok/s`** (`+28%`).
  - **Inkling-2-Mini (`strata-poly`):** New cross-platform Split-K Flash-Decode and looped-layer fusion lift PC `GSQ-RCO` **`+38%` decode** at 128K/256K (`67.1 / 41.5 tok/s`) and **`+34%`** at 5K (`116.9 tok/s`), and boost Steam Deck `GSQ-RCO-Q2_K_XL` **`2.87× / 1.81×` PP** and **`1.50×` short TG** (`4.97× / 3.02×` PP unbiased).
- **NemoChonk-Nano-95B-A7B support & optimization (`strata-poly`).** Added native support and early-route draft overlap in `NemoChonk::draft_step()`, overlapping MQA + shared-expert compute with CPU MXFP4 experts for **`+9.8%–11.0%` decode** and **`+3.5%` prefill** at `--cache-bias 0`, reaching **`1,639 / 54.4 tok/s`** on 20 GB (`1,612 / 53.2` on 16 GB, `1,267 / 24.3` on 12 GB, and **`1,146 / 48.2 tok/s`** at 188K filled context) at `--cache-bias 1`.
- **Concurrent parallel sessions & production hardening (`strata` + `unbiased-strata`).** Added `--batch N` / `--slots N` (up to 8 concurrent sessions per GPU) with optional `--batch-mtp`, fixed the `v0.1.02` unbiased Gemma-4 factual-parity bug, hardened staging/bounds/RAII safety across engines, and kept `third_party/llama.cpp` 100% clean upstream (`24/24` Windows CUDA + frontend suites, `24/24` Linux CUDA + frontend suites, and `8/8` Steam Deck HIP suites pass with `0` failures).
- **Benchmarks & docs:** Streamlined the README and updated all cross-model PC, 256K depth, and Steam Deck graphs to `v0.1.04`. [Round-8 PC & Steam Deck report](https://github.com/Noriel-cb/Pro-Strata/blob/v0.1.04/proofs-and-benchmarks/opt-round8-pc-and-deck.md) · [PC and Steam Deck, all models](https://github.com/Noriel-cb/Pro-Strata/blob/v0.1.04/proofs-and-benchmarks/all-models-pc-and-deck.md) · [256K depth scaling](https://github.com/Noriel-cb/Pro-Strata/blob/v0.1.04/proofs-and-benchmarks/release-metrics.md)

## Downloads

- [Windows x64 (CUDA 12)](https://github.com/Noriel-cb/Pro-Strata/releases/download/v0.1.04/Pro-Strata-v0.1.04-windows-x64-cuda12.zip): GTX 16, RTX 20, A100, RTX 30, and RTX 40 (`sm_75;80;86;89`, portable AVX2 + static CRT). CUDA 12.9 DLLs included. Needs NVIDIA driver 576.57 or newer.
- [Linux x64 (CUDA 12)](https://github.com/Noriel-cb/Pro-Strata/releases/download/v0.1.04/Pro-Strata-v0.1.04-linux-x64-cuda12.tar.gz): GTX 16, RTX 20, A100, RTX 30, and RTX 40 (`sm_75;80;86;89`, portable AVX2). Needs Ubuntu 26.04 or newer (glibc 2.43) and `sudo apt install libcudart12 libcublas12`.
- [Steam Deck (ROCm HIP)](https://github.com/Noriel-cb/Pro-Strata/releases/download/v0.1.04/Pro-Strata-v0.1.04-steamdeck-gfx1033-rocm10.tar.gz): Steam Deck (`gfx1033`) on SteamOS. The ROCm HIP runtime libraries (TheRock 10.2) are not included; `README.txt` lists them and the start command.
- **Everything else** (other AMD GPUs, RTX 50, GTX 10, older Linux): build from source.

      git clone --recurse-submodules --branch v0.1.04 https://github.com/Noriel-cb/Pro-Strata
      cd Pro-Strata
      make build

  The "Source code" downloads below don't build, because GitHub leaves out the llama.cpp submodule.

**SHA-256**
- `7822ad77fe8bf0a271f00005155059a99bb6d93116584a954f39a798ab57e584` Pro-Strata-v0.1.04-windows-x64-cuda12.zip
- `6561d88e76abbfdb1ad757da33e79054946f2284af739ba5dfdf4d5f9b140823` Pro-Strata-v0.1.04-linux-x64-cuda12.tar.gz
- `f4b9f13c06c22f6a74a042446ef895a9a516e59e1703f62ba67bac74cbe9e2ed` Pro-Strata-v0.1.04-steamdeck-gfx1033-rocm10.tar.gz

## Good to know

- Start: `unbiased-strata --engine strata-poly -m model.gguf --port 8080 -- --model model.gguf`. See `README.txt` in each download.
- Conversation files saved by builds before v0.1.01 aren't reused by this version; they start fresh.
- Not code-signed, so Windows SmartScreen may warn the first time.
- [Security](https://github.com/Noriel-cb/Pro-Strata/blob/v0.1.04/SECURITY.md) · MIT licence · [Credits](https://github.com/Noriel-cb/Pro-Strata/blob/v0.1.04/ACKNOWLEDGEMENTS.md). The CUDA DLLs in the Windows zip are NVIDIA's, under NVIDIA's licence.
