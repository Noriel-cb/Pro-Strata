# Pro-Strata

Pro-Strata (PROMPIT + Strata) is an engine for large mixture-of-experts models on small machines. The experts that do
not fit in VRAM stay in RAM or on the SSD, and the most-used ones are kept on the GPU. In front of it sits llama.cpp's
own OpenAI-compatible server code. Pro-Strata is a fork of [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata),
which is a fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) and
[Strata](https://github.com/Niko1221/Strata). The engines are theirs: see [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md).

**What has been run.** Linux with an NVIDIA GPU (an RTX 3080, also held to 4 GB to stand in for a small card), and the
Steam Deck (gfx1033, ROCm 10.2), where both engines run: Qwen3.6 on `strata-poly`, and since 13 November 2026
Qwen3.8-Flash-Next (83.6 GB, from the SSD) on `strata`. Not yet built or run: Windows, macOS, a discrete AMD card. Known: when the server is
stopped, the front end crashes on its way out (upstream's does too); answers are not affected.

PROMPIT can start Pro-Strata as a separate program, from a path the operator sets. The two projects share no code.
Pro-Strata is MIT; PROMPIT has its own licence.

## What is in it

| Program | What it does |
| --- | --- |
| `strata-poly` | the engine that reads a GGUF in place: Qwen3.5/3.6 MoE (and the models built on it, such as Ornith 1.5, Tiel Coder, Clover and MiniCPM-V 4.7), GLM 5.3 Flash, Gemma 4, DeepSeek 4, LFM2 MoE, and since PolyStrata poly.8 Flint 40B-A2.5B and Kolibri 1 ([docs/MODELS.md](docs/MODELS.md), one page a model in [docs/models/](docs/models/), [docs/HOW_IT_WORKS_MODELS.md](docs/HOW_IT_WORKS_MODELS.md)) |
| `strata` | Strata's original engine for Qwen3.8-Flash-Next ([docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)); the front end starts it by itself for a Qwen3.8 GGUF ([below](#one-engine-for-every-model)) |
| `strata-pack` | makes the pack `strata` reads from a Qwen3.8 GGUF: upstream's `iq_pack.py` in C++ |
| `strata-mtp` | makes the files `strata --mtp` reads (Qwen3.8's MTP draft layer) from a GGUF of the layer, such as Unsloth's `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`: upstream's `mtp_pack.py` and `mtp_rt.py` in C++ |
| `strata-dsv41` | the DeepSeek-V4.1 engine from Project Maya ([docs/DEEPSEEK41.md](docs/DEEPSEEK41.md)) |
| `unbiased-strata` | the front end: llama.cpp's server code, which runs an engine as a child process over its line protocol ([docs/BACKENDS.md](docs/BACKENDS.md)) |

Targets: Linux x86-64 with an NVIDIA GPU (CUDA 12.x, Pascal or newer), and AMD through HIP. The Steam Deck (gfx1033)
has its own section in [docs/AMD_HIP.md](docs/AMD_HIP.md#steam-deck-gfx1033-van-gogh-apu-pro-strata).

## Rules for this tree

1. **C++ only.** The code is C++, CUDA and HIP, and the build is CMake (with a thin `Makefile`). No Python, no shell
   harness, no installer. Upstream's Python tools are not here, and nothing here calls them.
2. **No network at build or run time.** ggml and llama.cpp come from the pinned `third_party/llama.cpp` submodule,
   not from a fetch. llama.cpp's curl and OpenSSL are off. The only download is your own `git submodule update`.
3. **Little to no dependencies.** CMake, a C++20 compiler, and the GPU toolkit (CUDA or ROCm). Any new library has to
   be agreed with the maintainer first. That is both a security rule and a maintenance one.
4. **Every upstream notice stays.** New code is MIT under the same `LICENSE`.

## Build

```bash
git submodule update --init
make build                 # NVIDIA: build/bin/{strata,strata-poly,strata-dsv41,libstrata_kq.so,unbiased-strata,strata-pack,strata-mtp}
make frontend              # the front end alone, no GPU toolkit needed
make test                  # the front end's C++ tests (seven programs), no GPU needed
```

AMD (HIP): this is the configure line the Steam Deck's builds use. `R` is the ROCm SDK root; the Deck uses AMD's
ROCm 10.2 (TheRock) SDK. Pro-Strata builds and runs with it on the Deck since 10 November 2026: its GPU
tests pass as the Deck's earlier engine's do, and it gives that engine's answer word for word.

```bash
R=/path/to/rocm-sdk
export ROCM_PATH=$R HIP_PATH=$R HIP_PLATFORM=amd HIP_DEVICE_LIB_PATH=$R/lib/llvm/amdgcn/bitcode
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1033 \
  -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_C_COMPILER=$R/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=$R/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R -DCMAKE_PREFIX_PATH=$R -Dhip_DIR=$R/lib/cmake/hip -DCMAKE_CXX_SCAN_FOR_MODULES=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_PREFILL_MMQ=ON \
  -DSTRATA_BUILD_DSV41=OFF -DSTRATA_BUILD_TESTS=OFF
cmake --build build-hip --target strata-poly unbiased-strata
```

Run it on the Deck with `AMD_OPT_FLUSH=0 HSA_ENABLE_SDMA=0`. [docs/AMD_HIP.md](docs/AMD_HIP.md) explains why, and its
Build section lists what ROCm has to provide.

## One engine for every model

The front end picks the engine from the model's own file, as llama.cpp's server does, so whatever starts Pro-Strata
(PROMPIT does) needs no setting per model. Give it `strata-poly` and a GGUF: a model `strata-poly` runs starts there
as before, and a Qwen3.8-Flash-Next file (`qwen4exp`) starts on the `strata` in the same folder. For that the front
end:

- makes the pack `strata` reads with `strata-pack` the first time, in `~/.cache/pro-strata/packs/`, and again only
  when the model's files change (9 s and 1.4 GB for UD-IQ3_XXS on the Steam Deck);
- takes the expert profile of the model's shape from `data/`;
- translates `strata-poly`'s options by name (`--kv q8_0` is strata's `int8`; `--lookup 0` turns its repeat guesses
  off; `--tail-skip` and `--vram-reserve-mib` mean the same in both; `--cache-bias F` is strata's
  `STRATA_ROUTE_PRIOR=F`) and says at the start which ones it leaves out;
- starts `strata` with `--vision` when the front end is given the model's projector (`--mmproj`), so a request with
  a picture is read rather than refused ("this engine was started without --vision");
- maps the experts from the GGUF when they would not fit in RAM, and sizes the expert cache from the free GPU memory
  (`strata` sets itself up for the machine at start: 1,200 MiB kept free on a GPU that shares system memory, and mapped
  experts read whole on I/O threads under Linux; each choice is printed as `strata auto:`, an option or variable you
  give is kept, and `--no-auto-setup` turns it off);
- with `--draft-model` naming a GGUF of the model's MTP draft layer (Unsloth's `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`),
  makes `strata`'s files of it with `strata-mtp` the first time, in `~/.cache/pro-strata/mtp/` (26 s on the Steam
  Deck), and passes `--mtp` with a three-token verify window while the layer is sure enough (`--spec 3 --spec-min-p
  0.5`). The layer takes about 840 MiB of GPU memory, which comes out of the expert cache.
  `--no-draft` turns it off, and the front end never picks a draft file by itself.

Starting `strata` by name with a pack still works as before. Measured on the Steam Deck (UD-IQ3_XXS, 32K context):
about 2.9 tokens/s written through PROMPIT, with at most 6.6 GB of its 8 GB of GPU memory in use. Long prompts are
read at about 40 tokens/s with the 1,200 MiB reserve (16K, no draft layer), and at 13 with the 2,048 MiB the app gives
(a smaller cache lends the prompt path smaller chunks). With the MTP draft layer and a 1,024 MiB reserve, answers
came 14-26% faster per question and a 29K-token prompt was read at 17.5 tokens/s. With the layer at 1,200 MiB (32K) a
2,513-token prompt was read at about 14 tokens/s, and at about 25 with `--prefill-head-alias` and 1,536 MiB, which lends
the output head's memory to the prompt path only for prompts longer than `--short-read` (64) tokens
([docs/PREFILL_HEAD_ALIAS.md](docs/PREFILL_HEAD_ALIAS.md#pro-strata-short-reads-keep-the-head); not turned on by
itself).
[docs/models/qwen38.md](docs/models/qwen38.md#pro-strata-on-a-small-machine) has every setting tried.

## Small cards: tight memory

An engine option of Pro-Strata's own. On a small card beside RAM that cannot hold the experts the card does not
(a 4 GB card and 10 GB of RAM for a 12.6 GB model), `strata-poly` turns guesses and expert swaps off and reads prompts
in smaller batches that borrow nothing from the expert cache. It also maps every expert outside VRAM when they fit in
free RAM with 0.5 GiB to spare, and otherwise holds the most-used ones with 2 GiB left free (upstream keeps 4). It
decides this by itself before loading (`--tight auto`); `--tight on` and `--tight off` force it, and an option given
on the command line always stays as given. Measured with Qwen3.6-35B-A3B UD-Q2_K_XL on a 4 GB stand-in: with 10 GB
of RAM, 4.7-7 tokens/s with upstream's defaults and 37-41 with tight memory; with 8 GB of RAM, 5-7.6 and 7.4-14.7.
Not yet run on a real 4 GB card or on Windows. Auto leaves it off for an integrated GPU, going by the driver's
`integrated` property: the Steam Deck's reads 1 through ROCm 10.2, and nine loads there had no tight line.
[UPSTREAM.md](UPSTREAM.md) has every run.

## What upstream had that Pro-Strata does not

- **The Python tools.** That includes the MTP makers (`mtp_fetch.py`, `mtp_pack.py`, `mtp_rt.py`), the profile and
  vocabulary makers (`make_profile.py`, `draft_vocab.py`), and the converters (`nvfp4_convert.py`, `ple_fp8_pack.py`,
  `embd_bf16_pack.py`). The pack maker, `iq_pack.py`, is in C++ as `strata-pack`, and the MTP draft layer's files
  are made by `strata-mtp` (both 13 November 2026). `strata-poly` reads a GGUF in place and needs none of them;
  `strata` reads what `strata-pack` and `strata-mtp` make. `strata-mtp` reads the layer from a GGUF, not from the
  BF16 checkpoint `mtp_fetch.py` downloaded, so that route is gone. An FP8 table still needs files made with
  upstream's tools. The draft vocabularies and expert profiles those tools made are shipped in `data/`, and the engine
  can learn an expert profile by itself (`--expert-profile-save`).
- **Some tests.** Upstream's Python fake engine: the front end's adapter test (`engine_test`) now runs against a C++
  stand-in (`frontend/tests/fake_engine.cpp`) instead. The HTTP end-to-end script, the i-quant fixture test (its generator was Python) and the AVX-512 disassembly
  check are also gone. The Intel SDE runs are kept.
- **The Intel Arc (SYCL) and Apple Metal ports**, the monitoring samples, and upstream's non-MIT control vector.

`UPSTREAM.md` lists every change against upstream. UnbiasedStrata's own README and plan are in `docs/history/`.

## Licence and credit

MIT: see [LICENSE](LICENSE). Credits and third-party notices are in [ACKNOWLEDGEMENTS.md](ACKNOWLEDGEMENTS.md), and
every name from the upstream histories is in [CONTRIBUTORS.md](CONTRIBUTORS.md). Model weights are not part of this
repository, and each keeps its own licence.
