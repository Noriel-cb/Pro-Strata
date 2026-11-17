# Acknowledgements and notices

Pro-Strata is a fork. Nearly all of its code was written by the people and projects below. Its own changes are listed
in `UPSTREAM.md`; the upstream histories stay in the upstream repositories. Everyone who appears in them is named in
[CONTRIBUTORS.md](CONTRIBUTORS.md).

## The line Pro-Strata comes from

| Project | Who | What Pro-Strata takes | Licence |
| --- | --- | --- | --- |
| [Strata](https://github.com/Niko1221/Strata) | Niko1221 and the Strata contributors | the original engine (`strata`), its kernels, the line protocol, the tests and most of `docs/`, including the paper in `docs/paper/` | MIT |
| [PolyStrata](https://github.com/simplexai-labs/PolyStrata) (formerly VecSzn/PolyStrata) | VecSzn and the PolyStrata contributors | `strata-poly`, which reads a GGUF in place (GLM 5.3 Flash, Qwen3.5/3.6 MoE, Gemma 4, DeepSeek 4, LFM2 MoE), at tag `v0.1.45-poly.1`, commit `d0cd84dc`, merged with `v0.1.45-poly.8`, commit `4de79331` (Flint, Kolibri, the GDN and flash-attention kernels, `--ram-experts-mib`, `--lock-experts`) | MIT |
| [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata) | Robert Karl | the fork Pro-Strata continues, at commit `ff19037a`: Python and downloads removed, the C++ front end `unbiased-strata` built from llama.cpp's own server code, llama.cpp as a pinned submodule, the CPU/GPU split on expert misses (#27), the MMQ launch work (#29), the DeepSeek-V4.1 import | MIT, under Strata's notice |
| [Project Maya](https://github.com/mw00/project-maya) | Peasant Smith (mw00) and the Project Maya contributors, including needmorevram | the DeepSeek-V4.1 engine (`strata-dsv41`, `src/dsv41/`, `include/strata/dsv41/`, `tests/dsv41/`), from release `v1.1.17` with later changes to `v1.1.26`, taken through Strata `v0.2.4` | MIT, notice in `third_party/project-maya/` |

`LICENSE` keeps Strata's copyright line word for word. The PolyStrata line is the one PolyStrata added to its own
`LICENSE` on 21 October 2026 (commit `4e9d2c3`). UnbiasedStrata published its changes under Strata's notice and added
no line of its own; Pro-Strata adds one for Robert Karl so that his work is named. The last line covers Pro-Strata's
own changes.

## Code by others inside the tree

- **ggml and llama.cpp** (MIT, Copyright (c) 2023-2026 The ggml authors). `third_party/llama.cpp` is a git submodule
  pinned to commit `44072a19` of [robertkarl/llama.cpp](https://github.com/robertkarl/llama.cpp): ggml-org
  `3cf03257` plus the parser commits that `UPSTREAM.md` lists. The front end compiles seven of llama.cpp's
  `tools/server` files unmodified. `third_party/ggml/` holds two ggml headers with ggml's `LICENSE`. Several kernels
  under `src/kernels/` are transcribed from ggml, and each such file carries ggml's copyright line. From PolyStrata
  poly.8, `src/poly/fattn_mma.cuh` is llama.cpp's flash-attention kernel (at `3cf03257`, its changes recorded in
  `src/poly/fattn_mma.patch`) and `src/kernels/cuda/gdn_mma*` is llama.cpp's GDN kernel (pull 29353, adapted from
  `7182ef71`; `gdn_mma_provenance.json` holds the hashes). Code that llama.cpp
  itself vendors keeps its own licence: see `LICENSE` and `licenses/` in the submodule, and `LICENSE-jsonhpp` for
  nlohmann/json.
- **exllamav3** (MIT, Copyright (c) 2025 Turboderp). The DeepSeek-V4.1 engine's EXL3 weights
  (`src/dsv41/vendor/exl3*.cu`, `include/strata/dsv41/exl3*.hpp`) follow exllamav3's format, codebooks and decode
  arithmetic, as those files say. [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3).
- **The AMD (HIP) backend** came from upstream contributors. `docs/AMD_HIP.md` names them and the cards each one
  validated.
- **The Intel Arc (SYCL) and Apple Metal ports** are not in Pro-Strata, but they are in the upstream histories. The SYCL port is
  maxfridbe's (Strata #423), with fixes from the people who tested it.

## Ideas

Upstream credits [Splash](https://github.com/incoai/splash), [ninfer](https://github.com/Neroued/ninfer) and
[HyperQwen](https://github.com/syv-ai/HyperQwen) for ideas, with references in the paper. Its Unsloth Q4 support
follows [eddoursul/Strata](https://github.com/eddoursul/Strata) (Strata #245).

## Models

No model weights are part of Pro-Strata. Each model file keeps its own licence: Qwen, GLM, Gemma, DeepSeek, LFM and
the quantizations made of them (ISTA-DASLab, Unsloth, UkisAI, neuralll and others named in `docs/MODELS.md` and
`docs/MODEL-FILES.md`). `data/` holds engine tables (draft vocabularies, expert profiles) and one chat template for
DeepSeek-V4.1, which is the GGUF's own template with its tags written out (`docs/DEEPSEEK41.md`). Upstream's control
vector under the Qwen Community License was removed.

## AI assistance

Most of Pro-Strata's own changes were written by Claude (Anthropic), and each such commit says so in a
`Co-Authored-By: Claude ...` line. The maintainer reviewed and directed that work and is responsible for it.

The upstream histories also name AI assistants as authors or co-authors: Claude (several models), GitHub Copilot,
OpenAI Codex, Gemini and Cursor. [CONTRIBUTORS.md](CONTRIBUTORS.md) lists only people. The assistants are noted here so that
the record is complete.

## No affiliation

Pro-Strata is an independent fork. It is not affiliated with, endorsed by or supported by Strata, PolyStrata,
simplexai-labs, UnbiasedStrata, Project Maya, ggml-org, the llama.cpp project, AMD, NVIDIA, Valve, Anthropic or any
model publisher. Their names appear only to credit their work and to say what Pro-Strata runs on.
