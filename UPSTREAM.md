# Relationship to upstream

## Pro-Strata (from 9 November 2026)

Pro-Strata continues UnbiasedStrata at commit `ff19037a` (robertkarl/UnbiasedStrata `main`). Everything below
"UnbiasedStrata" is that fork's own record and is unchanged.

**This repository starts with one commit** (17 November 2026): Pro-Strata's tree as it stood then, without the
history it was developed on. The history of Strata, PolyStrata and UnbiasedStrata, with every author, date and
message, stays in their own repositories (see Sources below and `ACKNOWLEDGEMENTS.md`); everyone in it is named in
`CONTRIBUTORS.md`. Every commit hash named in this file, in the records below and in the docs is upstream's, to be
looked up there. To see Pro-Strata's whole change against upstream, compare this tree with UnbiasedStrata `ff19037a`.

**One folder is not in Pro-Strata although upstream's history has it:** `data/experimental-speed-projection/`, a
control vector under the Qwen Community License 1.0 (not MIT) that came in with the Strata import. So the upstream
trees described below as "unmodified" are upstream's trees without that folder.

Pro-Strata's rule is stricter than rule 2 below: **no Python in the tree at all**, along with shell harnesses, installers
and anything that reaches the network. It is one commit per kind, so each can be reverted alone:

- **No Python:** 105 `.py` files, the harnesses that ran only through them or through shell scripts (`tools/acceptance`,
  `tools/pod`, `bench/correctness`, `frontend/tests/*.sh` and the Python fake engine), their data
  (`data/quant_quality`, `bench/profile_corpus.json`, `data/gguf_fingerprints.json`), `ref/`,
  `tools/requirements.txt` and `tools/hip/build_windows.bat` (a pip and nightly-wheel installer). CMake no longer
  probes for an interpreter. `iq_parity` builds but is not registered, `isa_guard_check` is gone, and `make test` runs
  `literals_test` and `picture_cache_test`.
- **No Intel Arc (SYCL) port:** `sycl/`, its profile and its three documents. `STRATA_ENABLE_SYCL=ON` now stops the
  configure.
- **No Apple Metal port:** `metal/`, `docs/MAC.md` and `include/strata/prefill/xmx_moe.hpp`. The core's
  `STRATA_GPU_METAL` blocks stay, never compiled, so those files stay equal to upstream's.
- **No non-MIT data and no deployment samples:** `data/experimental-speed-projection/` (Qwen Community License 1.0),
  `docs/monitoring/` and `tools/windows/enable_large_pages.ps1`.
- **gfx1033 (Steam Deck):** added to the unvalidated HIP list and the RDNA2 `sdot4` path, plus a section in
  `docs/AMD_HIP.md`.
- **Notices:** `LICENSE` gains the PolyStrata, UnbiasedStrata and Pro-Strata copyright lines under Strata's. There are
  new `ACKNOWLEDGEMENTS.md`, `CONTRIBUTORS.md` and `README.md`, and UnbiasedStrata's README and `PLAN.md` moved to
  `docs/history/`.

### PolyStrata poly.8 (merged 9 November 2026)

The commit "Import PolyStrata v0.1.45-poly.8 (4de79331) unmodified" is upstream's tag `v0.1.45-poly.8`, commit
`4de79331b49e553406860470fa3e96b5256e2e50`, every tracked file but the folder removed from this history (above); with
that folder it had upstream's tree hash (`1e84ec0a`). Its parent is the poly.1 import, so the merge after it compares
poly.8 with poly.1 and applies only what upstream changed between them.
Comparing this tree with PolyStrata's `4de79331` shows everything Pro-Strata and UnbiasedStrata do differently from
poly.8.

How the merge was settled:

- **Engine:** both sides kept. In `src/poly/engine.cpp` the fork's CPU/GPU split on expert misses (#27, `--stage-rows`)
  and its pointer-table launches for the cached experts (#29, `--mmq-tab`) stay, with poly.8's mixed gate/up layers
  (`gu_rows`, `up_mul`), its half-sum guard (`scale_rows` after the down launches) and its prompt-use counts added.
  The pointer-table path stays off for a mixed layer (it multiplies gate and up as one matrix). `src/poly/main.cpp`
  keeps the fork's three options and adds poly.8's `--stage-read-mib`.
- **Kept from poly.8:** the new sources (`src/poly`: Flint, Kolibri, `spill`, `stage_copy`, the flash-attention and HIP
  kernels and their tests; `src/kernels`: the GDN kernel and its provenance record; `include/strata/kernels/gdn_mma*`),
  `src/poly/fattn_mma.patch` (the record of how llama.cpp's kernel was adapted; nothing applies it at build), and the
  English documents (`docs/FLINT.md`, `docs/ORNITH.md`, `docs/HOW_IT_WORKS_MODELS.md`, `docs/models/*.md`, three
  figures). Where they say to run `setup.py` or a Python tool, see `docs/README.md`.
- **Not taken from poly.8**, by the rules above: its Python (`serve/`, `tools/*.py`), `metal/`, `bench/results/`
  (community result files), the translated documents, `Dockerfile.rocm`, and every change to a file Pro-Strata had
  already removed. `LICENSE` and `README.md` stay Pro-Strata's (the PolyStrata line was already in `LICENSE`).
  `.gitattributes` gains poly.8's line-ending rules for the GDN and flash-attention files only. poly.8's new
  `STRATA_GPU_METAL` blocks in `src/poly` stay, never compiled, as the core's do.

### Tight memory (`--tight`, 9 and 10 November 2026)

An engine option of Pro-Strata's own: `src/poly/tight.hpp` (the decision and the RAM rule, pure
arithmetic), `src/poly/tight_test.cpp` (`poly_tight_test`, 26 checks, seen to fail on three deliberate breaks),
`Engine::settle_tight()` in `src/poly/engine.cpp`, and `--tight auto|on|off` in `src/poly/main.cpp`.

**Why.** On a small card beside RAM that cannot hold the experts the card does not, every default makes the engine
read from the disk. Measured on the Ubuntu VM: Qwen3.6-35B-A3B UD-Q2_K_XL (9.9 GiB of routed experts), an RTX 3080
held to about 4 GB (`--vram-reserve-mib 16384`), the engine and front end in a systemd unit with `MemoryMax=10G`, the
model dropped from the file cache before each run, a warm-up and seven different questions, answers checked:

| Settings (on the 4 GB stand-in) | Tokens/s, seven answers |
| --- | --- |
| every default | 4.7-7.0 |
| every expert mapped (`--ram-experts-mib -1`), guesses on | 1.9-7.1 |
| mapped, `--window 1` (swaps on) | 3.8-14 |
| mapped, `--expert-swaps 0` (guesses and draft on) | 6-21 |
| mapped, `--expert-swaps 0 --no-draft` (guess window on) | 19-32 |
| mapped, `--window 1 --expert-swaps 0` | 34-39 |
| mapped, guesses off, `--expert-swaps 8`, small buffers | 3.6-15 |
| mapped, guesses off, swaps 0, `--prompt-batch 256 --stage-mib 128` | 36-42 |
| the same with the default RAM budget (free less 4 GiB) | 10-18 |
| the same with a budget of free less 1 GiB | 20-39 |
| at `MemoryMax=8G` (8.2 GiB of experts outside VRAM, 7.7 free): mapped | 1.5-3 |
| at 8G: the default budget (free less 4 GiB) | 5-7.6 |
| at 8G: a budget of free less 1 GiB | 9-19 once; the next time (6890 MiB) killed by systemd-oomd in the warm-up |
| at 8G: a budget of free less 1.5 GiB (6300 MiB), twice | 9.7-18.0, 9.6-18.0 |
| at 8G: a budget of free less 2 GiB (5800 MiB), twice | 7.4-13.2, 8.2-13.4 |
| mapped at 10G, about 0.9 GiB to spare | 34.8-39.8 |
| mapped at 9.5G, about 0.4 GiB to spare | 21.8-38.1 |
| mapped at 9G, about 0.1 GiB short | 8.0-20.2 |

Prompt lookup and the prompt cache's checkpoints (6 or 0) made no difference. After a 5,531-token prompt the answer
came at 17 tokens/s with the default buffers and 30 with the small ones, the prompt read at 291 and 283 tokens/s (the
second run may have found a warmer file cache). The default staging buffer borrows up to 2 GiB from the expert cache
while a prompt is read, which on a 4 GB card is the whole cache, given back by reading it in again. Mapping every
expert at `MemoryMax=7G` hung the VM, which came back after a restart: that is the failure the RAM rule keeps out.
The spare RAM at 9.5G and 9G is worked out from the 10G runs, which printed 9.1 to 9.6 GiB free; it moves by about
0.4 GiB from run to run with what the file cache holds. A budget is held memory, and the process ran 1.3 to 1.7 GiB
above it (the journal's peaks), which is why 1 GiB beside a budget was too little; mapped experts are file cache,
which gives way, so mapping needs less to spare. Every 8G run peaked at the cap with about 1 GiB of swap (the unit
allows 2), the 2 GiB budget included; none of those was killed.

**What it does.** Under tight memory, for each option the command line did not give: `--window 1`, `--expert-swaps
0`, `--prompt-batch 256`, `--stage-mib 128` with no read-widening, and for the experts outside VRAM: all of them mapped
when they fit in free RAM with 0.5 GiB to spare, else a budget of what is free less 2 GiB (upstream: 4 and 4).
`auto`, the default, turns it on before the load for one discrete card that would hold less than half of the routed
experts, beside RAM in which the rest do not fit with upstream's 4 GiB to spare; never for an integrated GPU (the
Steam Deck's experts in "VRAM" are in its RAM) or a split. The estimate is cautious (it counts a 1,024-token batch's
scratch): 0.4 GiB of experts on the stand-in's card where the load put 1.6. Without it every default is upstream's,
and `--tight off` keeps them always. With no swaps the cached experts stay the load's choice; an `--expert-profile`
from earlier runs makes that the most used.

**Checked (10 November, the built engine, no tight options given).** At 10G auto turned it on and mapped every
expert (9.6 GiB free): 36.8-41.4 tokens/s. At 8G, twice: a budget of 5866 and 5865 MiB, 7.4-14.7 and 8.5-14.5,
not killed. The front end's 13 checks at 4 GB: all pass (a 5,531-token prompt read at 291 tokens/s, the answer
after it at 13; 23 on the first try and 30 in the table's run, so that one moves a lot). The whole card: no tight line, all 13 pass, 199-208 tokens/s as before. The first try of this,
with 1 GiB beside a budget, is the oomd kill in the table. Not run: the GTX 1650 with 12 GB itself, Windows, and
a discrete AMD card.

**On the Steam Deck (10 November, ROCm 10.2, gfx1033).** No HIP build of `strata-poly` had compiled: the
`STRATA_BLOCKING_SYNC` block that came with UnbiasedStrata's main uses `cudaSetDeviceFlags` and
`cudaDeviceScheduleBlockingSync`, which `include/strata/hip_compat/cuda_runtime.h` (the header that build reads) did
not map; the commit "HIP: map cudaSetDeviceFlags and cudaDeviceScheduleBlockingSync" maps them. Then:
- HIP reports the GPU integrated (property and attribute both 1), so auto stays off. Nine loads had no tight line.
- The GPU tests: 61 pass, 8 skipped, `ple_parity` fails, as on the Deck's earlier engine (PolyStrata poly.1 with the
  fork's commits) and on poly.8.
- With the experts held still, all three gave the same 134-word answer to a 4,446-token prompt.
- Q2_K_XL at 32k with the operator's options, two rounds, against the Deck's earlier engine: a 4,446-token prompt read
  at 96-103 tokens/s against 63-65; a 23,066-token one at 78 against 72-73. The answers after them were at 12.0-13.3
  against 10.4-11.4, and at 8.4-9.9 against 9.4-9.5. Short answers: 12.7-18.1 against 5.3-13.7. poly.8 measured with
  this front end ran level with Pro-Strata.

The C++ tools stay, with the files they read: `tools/qwen35`'s two llama.cpp dump programs with their prompts and
pictures, `tools/hip`'s tuners and tables, `tools/vision`, `tools/trellis`, `bench/micro` and the gfx906 probe. The
DeepSeek-V4.1 engine stays.

### Speed line and read-ahead (12 November 2026)

- **Front end: a speed line once a second** while a request runs, in llama-server's own words (`slot print_timing:
  ... prompt processing, n_tokens = ..., progress = ...` while the prompt is read, `n_gen = ..., tg = ... t/s,
  tg_3s = ... t/s` while the answer is written; `frontend/strata_context.cpp`). The first second or two of a request
  can print `n_tokens = 0`, before the engine has reported. Checked on the Steam Deck (101 reading and 44 writing
  lines about a second apart) and on the RTX 3080.
- **strata-poly: `STRATA_WILLNEED`**, off unless set. Bit 1 asks the kernel to read ahead the pages `touch_pages()`
  touches; bit 2 for the mapped experts a call computes on the CPU and those an upload copies to the GPU. On the
  Steam Deck (Qwen3.6-35B-A3B UD-IQ3_XXS, three rounds each) it changed nothing measurable: 13.42 tokens/s off, 13.40,
  13.83 and 13.69 with 1, 2 and 3; greedy answers were the same with it off and on 3. One run on the RTX 3080 held to
  4 GB beside short RAM, under heavy memory pressure, read a long prompt at 145 tokens/s against 99.7 and answered at
  7.7 against 0.9 with 3; not repeated. It stays off.

### Qwen3.8 from a GGUF: `strata-pack`, and one engine for every model (13 November 2026)

- **`strata-pack`** (`include/strata/artifact/pack.hpp`, `src/artifact/pack_main.cpp`): upstream's `tools/iq_pack.py`
  in C++. It makes the pack `strata` reads (`index.txt`, `dense.bin`, `native_experts.txt`, `conversions.json`,
  `compat-bf16.json`) from a Qwen3.8-Flash-Next GGUF's shards. Ported: the standalone pack and `--compat-bf16`,
  dequantizing Q8_0 only. Refused with a message: `--base`, `--experts-bin`, NVFP4 and the other quantization types.
  It writes no tokenizer folder. `pack_test` (54 checks: its rounding against independent searches, every form path,
  a three-shard model in miniature read back with the engine's own index format, its refusals) and `pack_layout_test`
  (60 checks, built with ggml: Q8_0, BF16 and F16 bit-exact against ggml, and the engine's own `expert_layout_load`
  reading the result). Three deliberate breaks were each caught. On the Steam Deck it packs Unsloth's UD-IQ3_XXS
  (83.6 GB in four shards) in 9 s into 1.4 GB, and `strata` answers right from it.
- **The front end picks the engine from the model's header** (`frontend/engine_route.hpp`, `frontend/main.cpp`).
  Given `strata-poly` and a `qwen4exp` model, it starts the `strata` in the same folder. First it makes the pack when
  it is missing or was made from other files (in `~/.cache/pro-strata/packs/<model>-<hash of its path>`, stamped
  with each shard's name, size and time), takes the expert profile of the model's shape from `data/` (else writes a
  plain one), and translates strata-poly's options by name, saying which ones it leaves out. Every other model starts
  as before. `route_test` (76 checks, run by `make test`) holds the translation, the stamp and the profiles; its
  `--no-draft` check was seen to fail against the router before that fix.
- **The engine ends with its front end** (`PR_SET_PDEATHSIG`, `frontend/engine.hpp`, Linux). A front end killed while
  its model loads cannot stop its engine, and a caller that looks for the engine by the name it started
  (`strata-poly`) would miss a `strata`. Killed 1 s into a load, `strata` lived 7.8 s more without it and 66 ms with
  it.
- **Qwen3.6 through the new front end** (Steam Deck, three interleaved loads against the earlier build): no
  difference shown. Each build also differs from itself between runs on two of four greedy questions (the CPU share
  of expert misses depends on the free memory at start), so the comparison is by variants and speeds, not bytes.
- Measured runs on the Steam Deck: [docs/models/qwen38.md](docs/models/qwen38.md#pro-strata-on-a-small-machine).

### Qwen3.8's MTP draft layer from a GGUF: `strata-mtp` (13 November 2026)

- **`strata-mtp`** (`include/strata/artifact/mtp_rt.hpp`, `src/artifact/mtp_main.cpp`): upstream's
  `tools/mtp_pack.py` (the Q2_0 expert quantizer, its scale searched per 64 values) and `tools/mtp_rt.py` (the
  layout: `dense.txt`, `dense.bin`, `experts.bin`) in C++. Upstream made the files from the BF16 checkpoint that
  `tools/mtp_fetch.py` downloaded; this reads a GGUF of the layer (Unsloth's `mtp-Qwen3.8-Flash-Next-*.gguf`:
  `qwen4exp`, `nextn_predict_layers` 1, the layer as the last block), dequantizes every tensor (F32, F16, BF16, Q4_0,
  Q5_0, Q5_1, Q8_0, Q3_K to Q6_K, IQ4_NL, IQ4_XS, Q2_0) and writes it as upstream wrote the checkpoint's: experts
  Q2_0, attention, fc and shared expert Q8_0 (ggml's reference rounding), hyper-connections and routers BF16, norms
  F32. Each file is written under a temporary name and renamed, `dense.txt` last; a folder that already holds them is
  refused. Unsloth's Q4_K_M layer (2.8 GB) becomes 822 MB in 26 s on the Steam Deck, the same bytes on every run.
- **Three choices a GGUF forces, decided by acceptance** (Steam Deck, greedy, `--spec 2`, repeats off, three
  prompts): eh_proj's halves embedding first (hidden first: 0 of 159 guesses accepted, in all four combinations);
  the pre-fc norms as stored, since llama.cpp's converter already added 1 (59/92/82% against 52/83/78% with
  `--prefc-plus-one`); `--mtp-hnorm stream` (70/94/87% against pooled's 59/92/82%). The first two are options of
  `strata-mtp` with these defaults.
- **Tests.** `mtp_test` (48 checks: Q2_0 against an independent search including its ties, NaN and infinity
  refused; Q8_0 against hand-made ties; the expert blob's layout read back; a whole layer in miniature with its
  offsets, kinds and stamp, and its refusals: an existing folder, another architecture, a missing tensor, NaN in
  three paths, a wrong shape, a bad vocabulary). `mtp_layout_test` (62 checks, built with ggml and the CPU expert
  kernel: every dequantizer bit for bit against ggml's own `to_float`, Q8_0 against `quantize_row_q8_0_ref`, and
  `s2_expert_scalar` run on a blob of the real geometry against a double reference, rel 9.4e-7, with gate and up
  swapped 0.78). The kernel check runs in a child process: on the Steam Deck the kernel's AVX-512 code stops it with
  an illegal instruction, and the test says NOT RUN there; it ran on the VM. Ten deliberate breaks of the converter
  were each caught.
- **The front end makes and passes the layer** (`frontend/main.cpp`, `frontend/engine_route.hpp`): with
  `--draft-model` naming a one-file `qwen4exp` GGUF, it makes the files with `strata-mtp` in
  `~/.cache/pro-strata/mtp/<file>-<hash>` the first time (stamped with the file's name, size and time, made again when
  it changes) and passes `--mtp <dir> --mtp-hnorm stream`. Only a named file is used; `--no-draft`, before or after
  it, turns it off; a file that is not a draft layer is named with the reason. No draft vocabulary: the subset head
  (217 MiB) was as fast or slower than the model's own (3 MiB) with the cache it left (docs/models/qwen38.md). An
  earlier build of this change looked for `data/draft_vocab.bin` with the execute-permission check meant for programs
  and never found it; the first end-to-end run on the Deck showed it (a 3 MiB head where 217 was expected).
  `route_test` has 92 checks; five breaks of the new rules were each caught.
- **`strata` stops at no expert-cache slot on a GPU that shares system memory** (`src/program/generate.cpp`).
  Upstream's comment says the start stops when the auto-sized cache gets no slot; the code printed what makes room
  and went on, and with nothing to borrow the prompt path allocated its own buffers on top of the reserve. On the
  Steam Deck (the draft layer, a 3,072 MiB reserve) that took the GPU memory to within 140 MiB of its 8 GiB limit
  within 11 s, seven loads of eight. It now stops there when the device reports `integrated`; a card with its own
  memory goes on as before (#85 runs that way on a full 8 GB card; that branch has not been run since the change).
  Measured after: the 2,048 MiB reserve with the subset head (0 slots) stopped in 41 s at
  6,254 MiB; 3 slots (the full head at 2,048) ran, at most 7,161 MiB through a 2,513-token prompt.
- **Speed** (Steam Deck, UD-IQ3_XXS, 32K): with a 1,024 MiB reserve, 4.08-4.15, 3.57-3.59 and 3.58-3.59 tokens/s
  on three greedy questions against 3.44-3.76, 2.79-2.90 and 3.08-3.09 without the layer at the app's 2,048,
  74-94% of its guesses accepted, the GPU memory at most 7,368 MiB (6,345 without). A 29,342-token prompt: read at
  17.5 tokens/s and answered at 3.06 with the layer (768-token prompt chunks), against 13.4 and 2.74 without it at
  the app's reserve (512-token chunks), at most 7,382 and 6,359 MiB. The router as committed was run end to end
  through the line PROMPIT builds with `--draft-model` added: the files made again without the vocabulary, the
  same bytes as by hand, and reused on the next start.

### Set up by the engine, a wider MTP window, the head lent for long prompts only (14 November 2026)

- **The front end passes a three-token verify window with the MTP layer** (`--spec 3 --spec-min-p 0.5`;
  `frontend/engine_route.hpp`); without the layer it stays 2. Every guess is still checked by the model.
- **`--prefill-head-alias` takes `--short-read N`** (`src/program/generate.cpp`): a request whose fresh part is N
  tokens or fewer (64 unless given) keeps the output head and reads through the decode windows, so short requests no
  longer pay the swap. When the head comes back at another address, the verify windows' and the draft layer's captured
  graphs are dropped and captured again when next used (`Verifier::forget_graphs`, `MtpDrafter::forget_graphs`)
  instead of the engine stopping; that happened once on an RTX 3080, where the build before stopped and answered nothing
  more. Measurements: [docs/PREFILL_HEAD_ALIAS.md](docs/PREFILL_HEAD_ALIAS.md#pro-strata-short-reads-keep-the-head).
- **`strata --serve` sets itself up for the machine** (`include/strata/program/auto_setup.hpp`, the rules;
  `src/program/generate.cpp`, the reading): a 1,200 MiB reserve on a GPU that shares the system's memory, and whole-expert
  reads on I/O threads with reading ahead off (`STRATA_IO_PREFETCH=1 STRATA_IO_PF_AHEAD=0`) when the experts are mapped
  on Linux. A value the command line or the environment gives is kept, each choice is printed as `strata auto:`, and
  `--no-auto-setup` turns it off. The GPU is asked only after the engine's own device switch and PCIe probe, so it is the
  primary device (`STRATA_PRIMARY_DEVICE`). The front end no longer sets either (it did, from the Steam Deck's
  measurements), and the RAM figure behind its "do the experts fit in RAM" now stays under the process's cgroup limit.
  `auto_setup_test` holds the rules (22 checks). The front end and `strata` come from one build: a new front end with an
  older `strata` leaves a Steam Deck at the 700 MiB default, which reached 7,614 MiB of its 8 GiB in 8 s in a test.
- **Tried and dropped** (RTX 3080 VM, the same answers within each pair): a 1,536 MiB reserve on a large card with its
  own memory (no faster; a short answer 2.18-2.40 tokens/s against 2.52-2.55 at 700) and 2 I/O threads instead of 8 on a
  drive that reads no faster in parallel (the same speeds), and with them a one-second read of the drive at start.
- **Checked:** on the Steam Deck the line `strata` sets up wrote the same bytes as the front end's old line on five
  questions, a 2,513-token prompt twice among them, in three builds of this change, at the same speeds. On the RTX 3080 VM
  the two short questions were the same bytes as the old line in every load. The 2,513-token prompt's answer, counted
  per load: the old line with `--no-auto-setup` one answer in 3 loads; the set-up's line with a 1,536 MiB reserve one
  answer in 3 loads; the set-up's line at 700 MiB five different answers in 5 loads (all sound, the same speed), one of
  those loads with `--vram-reserve-mib 700` given. Not isolated: that prompt is not byte-reproducible on this engine in
  any case (on the Steam Deck it got two different answers within one load, on every line, the old one too), and the
  old line's own draft counts on it moved between loads with the same bytes. The clean control (the old line's two
  variables given, no reserve given, the set-up on: it sets nothing and flips no flag) has not been run. Not run: a
  model that fits in RAM (the rule is held by the test only),
  Windows, any GPU but these two.

### 4-bit attention caches through the front end (15 November 2026)

- **The front end passes `--kv q4_0` (or `q4`) and `--kv k8v4` to `strata`** for a model it runs
  (`frontend/engine_route.hpp`); until now it refused both, though `strata` keeps them (its q4_0 since upstream's PR
  #21). Each says what strata keeps: q4_0 keys and values after a 256-point Hadamard rotation; k8v4 int8 keys with one
  scale per 64 values and rotated q4_0 values. Its usage names them on one line (`kv formats for strata: ...`), so a
  program starting it can ask before passing one. `route_test` holds the mapping (seen to fail with it removed).
- **Measured before the change**, on the same line with only `--kv` changed: 7 of 7 checks for int8, q4_0, k8v4 and
  int8 again on the Steam Deck and on the RTX 3080 VM (docs/models/qwen38.md); **and after it**, through the front end
  itself on the VM with the MTP draft model: 7 of 7 for each of q4_0 and k8v4.

### 4-bit attention caches in `strata-poly` for Qwen3.5 / 3.6 (15 November 2026)

- **`strata-poly --kv q4_0` and `--kv k8v4`** for `qwen35moe` and `clover_moe` models with heads of 256 values (refused
  at load for anything else, and on Metal): q4_0 keys and values, or q8_0 keys and q4_0 values, each q4 side turned by
  `strata`'s own 256-point Hadamard transform before it is stored. The transform moved unchanged from
  `src/kernels/cuda/kv_q4.cu` into `include/strata/kernels/fwht256.cuh`, which both engines launch; `strata`'s kernels
  have the same machine code with and without the move (`cuobjdump -sass`, sm_75 and sm_86). The stores round as
  `strata`'s `kv_append_q4` does, byte for byte. The usage lists the caches on one line (`kv formats: ...`), so a
  program starting the engine can ask first. The whole account, with what was measured: docs/Q8_KV.md, "The 4-bit
  caches for qwen35moe".
- **What it buys is memory, not speed:** on Qwen3.6-35B-A3B a token's cache costs 6,336 bytes (q4_0) and 9,152
  (k8v4) against 11,968 (q8_0); on the Steam Deck the speeds and the 7 checks are the same for all three, and a parked
  conversation comes back in each format. On the one 29,336-token prompt measured, every quantized cache agreed less
  with fp16 than on the shorter ones: a mean KL of 0.012 for q8_0, 0.026 for k8v4 and 0.032 for q4_0 (fp16 against
  itself 0.0017); one prompt of 88 steps, a sign rather than a measurement.
- `strata-poly`'s own `k8v4` keeps ggml q8_0 keys (a scale a 32-value block); `strata`'s keeps int8 keys (a scale per
  64). The value side is the same.
- Not run: Windows, Metal, a Qwen3.5 / 3.6 MoE model on CUDA (only its kernels, on the RTX 3080).

### `--plan`: what a model takes, asked before a start (20 November 2026)

- **`strata-poly --plan` and the front end's `--plan`** print what a model takes, from its header alone, given the
  command line a start would get, then exit. The lines are `plan: model ARCH ENGINE`, `plan: kv NAME...`,
  `plan: kv8 NAME` (when the model has an 8-bit cache), `plan: cache-bias yes|no`, and `plan: refuse WHY` when those
  options would be refused at load. The exit code is 0 for any answer, 2 when the model cannot be read. This is for
  PROMPIT's KV QUANT and CACHE BIAS on every model, so that PROMPIT asks the engine instead of keeping lists of its own.
- **The rules are in one place, `src/poly/kv_rules.hpp`.** It holds, per model type:
  - the caches it takes, by type and by its heads (q8_0's 32-value blocks, q4's 256-point rotation, Gemma 4 int8's 64
    or 128+ values);
  - its 8-bit cache, and whether it takes the cache bias;
  - whether strata-poly runs it at all.

  `Engine::open`, the four engines' head checks (`qwen35`, `kolibri1`, `lfm2moe`, `gemma4`) and `--plan` all call it.
  Every refusal keeps its words byte for byte. `KvFmt` moved there from `engine.hpp` unchanged. One behaviour moved: a
  model type with no engine is now refused right after the cache rules, before the device count, in the same words.
- **The front end answers a `strata` model (qwen4exp) itself.**
  - Its caches come from one table that its `--kv` translation also reads (`kStrataKv`: fp16, int8 (also q8_0),
    q4_0 (also q4), k8v4; kv8 int8).
  - Its refusal is `route_engine`'s own on the same options.
  - Nothing is made: no pack, no MTP files.

  Any other model goes to `strata-poly --plan` with the options after `--`; the front end execs it. `--plan` counts on
  either side of `--` and needs `--engine strata-poly`. The default with no `--kv` (int8) is unchanged.
- **Tests:**
  - `poly_kv_rules_test` is new and host only (101 checks); `route_test` has case 11 (147 checks in all).
  - Eight rules were broken one at a time, and each made its test fail.
  - One new `route_test` check crashed on one of those breaks; it now guards its index.
- **Measured on the Steam Deck** (gfx1033, a build beside the app's engine):
  - Every model there answered in 0.06 to 0.25 s.
  - Under strace, no `--plan` opened `/dev/kfd` or `/dev/dri`. A real load in the same trace opened them 3 times.
  - A real start refused with the same words as the plan's refuse line, and opened no device.
  - Qwen3.6-35B-A3B loaded at the plan's kv8 (q8_0) and at k8v4.
  - The front end's relayed answers equal strata-poly's own.
- **What it does not cover:** the plan answers for the caches, the bias and the model type, not for every check a load
  makes. Gemma 4 E4B (per-layer embeddings) gets no refusal line and is still refused at load, in its own words.
- Run since on an RTX 3080 under WSL. Not run: Windows, Metal.

### Windows x64 with MSVC 2022 and CUDA 12.x (written 20 November 2026; built and run 21 November 2026)

**Built and run on Windows once** (21 November 2026, at 63fd695): Windows 11, Visual Studio 2022 17.14 (MSVC 14.44),
CUDA 12.9.1 from NVIDIA's redistributable zips, CMake 4.2.3, Ninja 1.13.2, one RTX 3080 (20 GB, sm_86).

- **Build.** The commands as first written failed on one file, llama.cpp's `src/llama-chat.cpp` (15 errors): its `LU8`
  macro picks a branch on `__cplusplus >= 202000L`, and MSVC reports `__cplusplus` as 199711L unless `/Zc:__cplusplus`
  is passed, so under C++20 its u8 literals stayed `char8_t`. With `-DCMAKE_CXX_FLAGS="/DWIN32 /D_WINDOWS /EHsc
  /Zc:__cplusplus"` (now in the commands below) all 738 steps built: the six programs and `strata_kq.dll`, no error.
  That build differed from the printed commands: `-DSTRATA_BUILD_DSV41=OFF` (so no `strata-dsv41`) and
  `-DSTRATA_BUILD_TESTS=ON` (the engine tests below), the toolkit given by `CMAKE_CUDA_COMPILER` and `CUDAToolkit_ROOT`.
  The commands as printed were not run.
- **Tests.** The five engine tests (poly_kv_rules 101 checks, poly_tight 26, auto_setup 22, reasoning_cap 31, route
  153) and the front end's ten passed. `server_task_copy_test` failed only on line ends: Git for Windows' installer sets
  `core.autocrlf=true` system-wide, the submodule takes it (the repository's own config does not reach a submodule),
  and its `server-task.cpp` was checked out with CRLF. The test now reads `\r\n` as `\n` on both sides: it passes on
  that checkout and on an LF copy, and fails a copy with a changed line on both (MSVC; the same with g++ on Linux).
- **Run.** Qwen3.6-35B-A3B (UD-IQ3_XXS) served by `unbiased-strata.exe` and `strata-poly.exe`: up in 6 to 20 s, the
  right answer, 10,496 of 10,496 routed experts in VRAM (11.2 GiB), about 140 tokens/s generating. `--plan` answered as
  on Linux. The programs need `cudart64_12.dll`, `cublas64_12.dll` and `cublasLt64_12.dll` (beside them, or on
  `PATH`) and the Visual C++ runtime.
- **Inside another Job Object.** A program that runs the front end in a job allowing one active process stops the
  engine from starting: the front end's `CreateProcessW` is refused, "Not enough quota" (1816). Such a job needs room
  for two; `strata-pack` and `strata-mtp` are waited for before the engine starts, so two is the most at once. The
  front end ended with TerminateProcess ended the engine (its own job).
- **Not run on Windows:** Ctrl+C or Ctrl+Break in a console, a picture, a pack or MTP model, any GPU but that RTX 3080.

- **Front end.** The engine is started with `CreateProcessW` inside a Job Object with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, so it ends with the front end however that ends (Linux: `PR_SET_PDEATHSIG`,
  unchanged). It gets the same environment additions as on Linux (`STRATA_ROUTE_PRIOR` and the others), a variable
  already set being kept. `strata-pack`, `strata-mtp` and `strata-poly --plan` are started the same way; `--plan`
  returns strata-poly's exit code (0 for an answer, 2 when the model cannot be read).
- **Paths.** Caches are under `%LOCALAPPDATA%\pro-strata` (Linux: `~/.cache/pro-strata`, unchanged). Drive letters,
  `\` and spaces are handled; programs are found with `.exe`. Not handled:
  - a shard file name with a space (upstream's `native_experts.txt` is space-separated);
  - a pictures temp folder whose path has a space or `=` and no short name (refused with a message);
  - paths over 260 characters.

  The engines open files with both ANSI and UTF-8 calls, so a path with a character outside ASCII is not promised to
  work in them.
- **Stopping.** Ctrl+C stops the front end, which sends the engine `QUIT`, so the learned expert profile is saved.
  Ctrl+Break, or closing the console window, ends the engine at once and the profile of that run is not saved. A
  stopped front end exits 1, as on Linux.
- **Rules in one place:** `frontend/os_rules.hpp` (pure, tested on Linux for both systems), `frontend/os_win.hpp` (the
  Win32 calls). `frontend/tests/fake_engine.cpp` is a C++ stand-in for an engine, so `engine_test` runs again.
- **Tests on Linux** (`make test`): literals_test and picture_cache_test all passed; route_test 152 checks (147 before,
  5 new); reasoning_cap_test 31; os_rules_test 73 (new); engine_test 10 cases (7 before, 3 new); plan_test 17 (new).
  - Breaks seen failing on Linux (10): `\` not a separator, `.exe` kept, USERPROFILE before LOCALAPPDATA, the Linux
    cache path changed, the closing backslashes not doubled, a set variable overwritten, any pictures path accepted,
    `--plan` exiting 0 on an unreadable model, no `PR_SET_PDEATHSIG`, a dead engine's code off by one.
  - Breaks written for Windows and not run (4): `--plan` returning 0 in place of strata-poly's code, a job without
    `KILL_ON_JOB_CLOSE`, arguments joined without quoting, `_wrename` in place of a replacing rename.
- **Checked short of a Windows run:** the front end's Windows branches and the new tests compile with MinGW-w64 g++
  (not MSVC; nothing was run).
- **Not run when written:** MSVC, CUDA 12.x on Windows, any engine on Windows, the Job Object, `%LOCALAPPDATA%` (the
  first four ran on 21 November, above).
- **Build and test commands** (x64 Native Tools Command Prompt for VS 2022; Ninja and CMake come with Visual Studio;
  a CUDA 12.x toolkit, 12.4 or newer with VS 2022 17.10 and later; `C:\Pro-Strata` is the checkout):

  ```bat
  cd /d C:\Pro-Strata
  git submodule update --init
  rem the seven programs for an RTX 3080 (sm_86)
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
    -DCMAKE_CXX_FLAGS="/DWIN32 /D_WINDOWS /EHsc /Zc:__cplusplus" ^
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON ^
    -DSTRATA_BUILD_DSV41=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared ^
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=C:/Pro-Strata/build/bin -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=C:/Pro-Strata/build/bin
  cmake --build build --target strata strata-poly strata-dsv41 strata_kq unbiased-strata strata-pack strata-mtp
  rem the front end's tests, no GPU toolkit needed
  cmake -S . -B build-frontend -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl ^
    -DCMAKE_CXX_FLAGS="/DWIN32 /D_WINDOWS /EHsc /Zc:__cplusplus" ^
    -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DCMAKE_RUNTIME_OUTPUT_DIRECTORY=C:/Pro-Strata/build-frontend/bin
  cmake --build build-frontend --target unbiased-strata literals_test picture_cache_test route_test ^
    reasoning_cap_test os_rules_test fake_engine engine_test plan_test parse_drop_log_test server_task_copy_test ^
    upstream_copy_test
  build-frontend\bin\literals_test.exe
  build-frontend\bin\picture_cache_test.exe
  build-frontend\bin\route_test.exe "%TEMP%\pro-strata route test"
  build-frontend\bin\reasoning_cap_test.exe
  build-frontend\bin\os_rules_test.exe
  build-frontend\bin\engine_test.exe build-frontend\bin\fake_engine.exe
  build-frontend\bin\plan_test.exe build-frontend\bin\unbiased-strata.exe build-frontend\bin\fake_engine.exe "%TEMP%\pro-strata plan test"
  build-frontend\bin\parse_drop_log_test.exe
  build-frontend\bin\server_task_copy_test.exe frontend\server-task.cpp third_party\llama.cpp\tools\server\server-task.cpp
  build-frontend\bin\upstream_copy_test.exe frontend\chat.cpp third_party\llama.cpp\common\chat.cpp ^
    frontend\jinja-value.cpp third_party\llama.cpp\common\jinja\value.cpp
  ```

  `-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared` follows upstream's #585 note (MSVC with CUDA 12.x fails with LNK1169 on the
  static runtime); built this way on 21 November, the static runtime not tried. `/Zc:__cplusplus` is the flag the
  first build lacked; the other three are CMake's MSVC defaults, which `CMAKE_CXX_FLAGS` replaces. The programs then
  need `cudart64_12.dll`, which the toolkit puts on `PATH`.

### Tool-call parse drops logged without the model's text (21 November 2026)

- **What it was.** `update_chat_msg` in the submodule's `tools/server/server-task.cpp` (UnbiasedStrata's "the final
  parse keeps streamed calls") printed the whole generated text, thinking included, between `=== BEGIN ===` and
  `=== END ===` on two warnings: a parse that failed, and a re-parse that dropped tool calls. A partial drop fires on
  every token while a call is incomplete and reprints the growing text each time, so the log grew with the square of
  the reply, and the conversation landed in the engine log that PROMPIT shows and may keep.
- **Measured** (a Pump run on Qwen3.8 Flash-Next through the front end, WSL, RTX 3080, 21 November 2026, about 3 hours
  of one load): 22,042 engine log lines; 514 dumps (504 partial, 10 final, 0 failed); 10,251 lines of raw model text.
  The runs were unaffected: the streamed calls were kept.
- **Now** each warning is one line with no model text: partial or final, the call counts, what was done, the parser's
  `e.what()` for a failure, and the text's length in characters. Only a request's first partial drop is logged; the
  count is on its final drop line, or on one summary line at its final parse when that parse dropped nothing. The
  returns, diffs and kept calls are unchanged; only the logging changed.
- **Where.** The submodule is not ours and nothing is patched at configure, so `strata_llama_server` builds
  `frontend/server-task.cpp`, a copy with only marked blocks changed (the upstream lines they replace kept in them),
  as `strata_context.cpp` replaces `server-context.cpp`. The lines are made in `frontend/parse_drop_log.hpp`.
- **Tests:** `parse_drop_log_test` (no model text in any line, one line each, partial drops once per request, the
  counts) and `server_task_copy_test` (the copy with its blocks restored equals the submodule's file byte for byte,
  so a pin bump that changes `server-task.cpp` fails `make test`; no code line of the copy prints the text).
- **Not covered:** `common_chat_peg_parse` (`common/chat.cpp`, submodule) still logs the unparsed tail of the text
  with `LOG_WRN` when a parse fails (0 times in the run above). Not run: a real load.

### Inkling 2 Mini in `strata-poly`, text (22 November 2026)

- **What.** `strata-poly` runs Inkling 2 Mini (llama.cpp architecture `inkling2`; the GGUF is Unsloth's, whose file
  follows Unsloth's own, unpublished llama.cpp fork). 24 layers; the core, layers 6-17, runs three times, so the graph
  has 48 places, each with caches of its own. The depth mix, the short convolutions, the bias by distance with a
  per-token sink, and 128 experts (8 a token) with the SITU activation and a scale per expert.
  `src/poly/inkling2.{hpp,cpp}`, `src/poly/inkling2_kernels.{hpp,cu}`; `kv_rules.hpp` admits `inkling2`.
- **The experts.** NVFP4 experts (GGUF type 40) run on the card: `native_mmvq` takes type 40 through `iq_mmvq`
  (`vec_dot_nvfp4_q8_1`), and a batch through llama.cpp's NVFP4 MMQ instance with Q8_1 activations (`mmq.cu`). On
  Blackwell llama.cpp's NVFP4 tiles want FP4 rows and a scale buffer instead, so `Mmq::fits` leaves NVFP4 out there.
  SITU and each expert's gate|up scale are applied in `ink::situ_rows`, and in `cpu_experts` (`ExpertSitu`,
  `CpuExpert::gu_scale`) for the CPU's share. BF16 experts (layers 20-23 of UD-Q8_K_XL) run on the CPU. A later
  pass's copy of a core layer computes with the first pass's experts (`Engine::expert_layer()`, `owns_experts()`),
  so the expert cache holds each layer's experts once. For every other model `expert_layer(il)` is `il`, a no-op.
- **Proved** on the PC (RTX 3080 20 GB, Windows, CUDA 12.9, UD-Q8_K_XL) against Unsloth's llama.cpp b12588, whose own
  runs repeat exactly. Fixed prompts of 35, 1,651 and 9,287 tokens, 32 greedy steps with the top 20 log-probabilities:
  the same most likely token at 32, 30 and 31 of 32 steps; mean KL 2.3e-4, 2.7e-3 and 1.3e-3. Unsloth against itself
  with other settings (`-fa off`, `-ub 128`, f32 caches) moves 4e-3 to 7e-3 on the 1,651-token prompt.
  `src/poly/inkling_ref.cpp` (target `inkling_ref`) is llama.cpp's graph in float32 on the CPU, the reference the
  port was proved against stage by stage. `poly_ink_expert_parity` checks the card's and the CPU's experts against a
  double-precision expert (the two agree to under 5e-7). Qwen3.6-35B-A3B, greedy with its top 5 per step, is
  byte-identical before and after, with the experts on the card and on the CPU.
- **Speed** (the same PC, a short chat): 17.6 tokens/s; Unsloth's llama.cpp writes 27-29. Not tuned yet.
- **The front end.** The submodule's llama.cpp reads the vocabulary and renders and parses the chat, and it lacked
  three things:
  - its vocabulary-only load does not know the pre-tokenizer `inkling2`: the vocabulary-only retry in
    `frontend/strata_context.cpp` names it `gpt-4o` for such a file. llama.cpp's own `inkling2` entry (pull 32217) is
    GPT-4o's split with clean_spaces off, which is this tree's `gpt-4o` entry, plus a cleared BOS id the file never
    uses;
  - its Jinja engine threw on `tojson(sort_keys=true)`, which Inkling's template calls for tool specs and tool calls;
  - it has no Inkling parser, so every reply kept its closing `<|end_message|>`.
  The last two are upstream's fixes (ggml-org/llama.cpp `e1925b3695`, pull 32366; `4ddf2b9470`, pull 32381), built
  without patching the submodule: `frontend/jinja-value.cpp` and `frontend/chat.cpp` are marked copies of
  `common/jinja/value.cpp` and `common/chat.cpp`, `frontend/chat-inkling.cpp` is upstream's parser adapted to this
  tree (the prompt is one string here, so it has no media split; the parser is saved into `data.parser`), and
  `CMakeLists.txt` builds `llama-common` from them. The template test (`<|message_user|>` and `<|content_image|>`)
  matches only Inkling's files among the 71 bundled templates and the 25 GGUFs on the PC. Through the front end
  against Unsloth's llama-server: plain, streamed, multi-turn and truncated replies are identical in every field
  (content, reasoning, raw text, prompt, token count); a tool call is the same. Qwen3.6 through the front end is
  identical before and after.
- **Tests:** `upstream_copy_test` (each copy, with its marked blocks restored, equals the submodule's file byte for
  byte, so a pin bump that changes either file fails `make test`; CMake stops if `llama-common` no longer lists the
  two files).
- **Not covered:** a reply cut inside a tool call; `response_format`. Strata's answer to the same request can differ
  between runs where two tokens are nearly tied (two cases checked, 0.02 and 0.04 apart in Unsloth's own
  log-probabilities), as for other models; Unsloth's does not. Pictures: the next section.
- **Linux and the Steam Deck** (22 November 2026): built with CUDA for a GTX 1650 (`PORTABLE=1`) and with HIP for the
  Deck (gfx1033), and checked the same way on UD-Q3_K_XL (no BF16 experts) against Unsloth's b12588 on Linux: 35
  tokens, 32 of 32 on both (KL 1.3e-4, 2.1e-4); 1,651 tokens, 31 and 32 of 32 (KL 2.7e-3, 1.7e-3).
  `poly_ink_expert_parity` passes on both.

### Inkling 2 Mini, pictures (22 November 2026)

- **What.** Inkling's picture encoder (llama.cpp projector `inkling2v`: patch 20, merge 2, 23 blocks, a class
  position embedding) is newer than the submodule's pin, so it is back-ported from llama.cpp master `19bc41dbb4`
  without patching the submodule: `frontend/mtmd/` holds marked copies of `clip-impl.h`, `clip-model.h`, `clip.cpp`,
  `models/models.h`, `mtmd.cpp`, `mtmd-image.h` and `mtmd-image.cpp` (only the `inkling2v` cases added: its tensor
  names, hyper-parameters, graph, preprocessing and output size), plus upstream's `models/inkling2v.cpp`.
  `cmake/strata_mtmd.cmake` copies the submodule's `tools/mtmd` into the build folder with the copies over it and
  builds `mtmd` (the front end's and `tools/vision`'s) from there, so every mtmd file compiles against the same
  headers; CMake stops if a copied file is missing.
- **The layout** is the one Unsloth's build and llama.cpp master give: a picture gets a message block of its own,
  `<|message_user|><|content_image|>` + its rows + `<|end_message|>`, before the text's block. The pin's chat code
  hands the template one text per message, so `frontend/inkling_media.hpp` splits the server's own media marker out of
  a text block after the template is applied (only Inkling's template with a projector loaded). The picture's
  placeholder token is `<|unused_200054|>` (`picture_placeholder.hpp`).
- **The engine.** `strata-poly` reads a picture's rows in calls of their own (`whole()` splits a prompt at a
  picture's edges), causally with sequential positions, and without the input norm the text's embeddings get, as
  llama.cpp does for embedding input.
- **Proved** against Unsloth's llama.cpp b12588 with the same mmproj (`mmproj-ink2-mini-BF16`), three pictures (640x400;
  800x450, padded; 1024x1024, resized under the 300-row cap): the prompt is the same length (193, 267, 316 tokens) and,
  with Unsloth's 32 greedy tokens forced, the same most likely token at 32 of 32 steps on the PC (UD-Q8_K_XL, mean KL
  4e-4 to 8e-4; with the input norm put back on the rows: 23-24 of 32, KL 0.36-0.97), and at 32, 31 and 32 on the Steam
  Deck (HIP) and on a GTX 1650 under Linux (UD-Q3_K_XL; the one miss is a near-tie, 0.11 apart in Unsloth's own
  log-probabilities). Through the front end the replies begin with Unsloth's words. The other projectors are untouched:
  `strata-vision`'s rows for Qwen3.8 Flash-Next, Qwen3.8-27B and Gemma 4 are byte-identical before and after, and a
  Gemma 4 picture chat through the front end is identical in every field.
- **Tests:** `inkling_media_test` (nine layouts); `picture_placeholder_test` (the `inkling2` entry);
  `upstream_copy_test` now checks the seven `frontend/mtmd` copies too.
- **Not covered:** the encoder on the card (`--mmproj-gpu`); the encoder built with MSVC gives rows that differ from
  the Linux builds' by a mean of 6e-4 (both match Unsloth); a picture placed after the text is covered only by the
  unit test.

### Inkling 2: mainline's layout, the DSpark drafter, three more caches and the cache bias (25 November 2026)

- **Mainline's layout.** `strata-poly` also reads Inkling 2 Mini as mainline llama.cpp writes it (`inkling2_loop`:
  `block_count` counts the file's layers once, the per-layer lists hold one value a file layer, and
  `<arch>.loop.varying` must be 0), beside Unsloth's (`inkling2`, read as before). Splitting it across cards is
  refused. The front end's picture placeholder knows both names.
- **The DSpark / DFlash drafter** (`--draft-model`, a `dflash` GGUF such as `dspark-Inkling-2-Mini-Q8_0.gguf`): a
  separate model that guesses a block of tokens from four of the target's layers (`dflash.target_layers`) and, for
  DSpark, a Markov head over the token before. Its six kernels are Inkling's own, in `inkling2_kernels.cu`. Refused at
  load: another architecture, another width, a target layer outside the layers as they run, heads over 256 values, a
  sliding-window layer without a window. Its rows (the target layers' captures and each drafter layer's context keys
  and values) are saved and brought back with a parked conversation, after the layers' own.
- **Caches:** `--kv q8_0`, `q4_0` and `k8v4` for Inkling's attention (ggml's blocks of 32; q4_0 unrotated, as
  llama.cpp's cache is), listed in `kv_rules.hpp`. Card rows save and load every buffer.
- **`--cache-bias`** for Inkling: added to the router's logit of each expert on the card before its gate is taken for
  the pick, as qwen35moe's is added to its scores; the weights stay the unbiased gates. On the gate itself (0 to 1) a
  bias of 1 outranked any gap between two gates, and a tool call failed. `Engine::route_biased()` carries both models;
  qwen35moe's softmax re-weighing moved there unchanged.
- **`--plan`** for Inkling 2: `kv fp16 q8_0 q4_0 k8v4`, `kv8 q8_0`, `cache-bias yes`, and a new line, `plan: draft
  dflash` (none of them on Metal). PROMPIT v12.132 passes a drafter only where that line is printed.
- **Also in this change:** Q2_0 experts, and under HIP NVFP4 experts, take prompt batches on the card (MMQ;
  `poly_mmq_tiles_test` checks each against ggml's own `to_float`). On a GPU that shares the system's memory (the Steam
  Deck) the defaults are a 2048 MiB reserve kept whole and 128 MiB staging; a card with its own memory is unchanged.
- **Proved** on the PC (RTX 3080 20 GB, Windows, MSVC 2022 + CUDA 12.9, UD-Q8_K_XL):
  - every cache answers right at fp16's decode speed (26.9-28.7 tok/s on a 900-token answer; fp16 27.8);
  - the drafter: 20 to 22 of 32 to 37 guesses accepted on a one-sentence answer; on the 900-token answer it moves
    from run to run (38 of 60 to 250 of 279), the model checking every guess;
  - the cache bias at 1 called the tool every time and decoded the answer at 33.6 tok/s;
  - a picture with q8_0, the bias and the drafter together answered right;
  - a 13,267-token prompt gave its three buried facts back in every mode;
  - the 50-question answer set scored 50/50 at bias 0, 0.5, 1, 1.5 and 3, and 49 at 2;
  - a conversation parked and brought back (`--conversation-cache-mib`) drafted as well as one that never left (78 of
    82 and 95 of 98 accepted, against 87 of 92). Before the drafter's rows went into the card rows: 31 of 48, against
    55 of 61. Answers after the first request can part at a near-tie from run to run, parked or not;
  - a drafter whose header says 288-value heads is refused at load, in those words.
  Built with g++ 13 + nvcc on Linux (WSL, sm_86), where `poly_kv_rules_test` (123 checks), `poly_tight_test` and the
  front end's tests pass.
- **Not run:** the Steam Deck (HIP) and the GTX 1650 under Linux since these changes; Unsloth's own layout (`inkling2`)
  since the mainline change; fp8 caches. Inkling 2 has no MTP block.

### Speed and prefill work (27 November to 2 December 2026)

Four commits changed the engines' kernels and defaults after the Inkling 2 work above. Each was developed on a local
branch and committed to `main` whole. Their measurements, parity checks and test runs are recorded in
`proofs-and-benchmarks/RESULTS.md`, on the owner's machines (Windows 11 with an RTX 3080, WSL2, a Steam Deck and a GTX
1650 VM). This record lists what changed and where it is measured; it repeats no number.

| Date | Commit | What changed | Recorded in `RESULTS.md` |
| --- | --- | --- | --- |
| 27 Nov | `0c233ec`, speed campaign (46 files) | Inkling 2 Mini: sliding-window K/V rings, native sm_80+ BF16 GEMM, physical expert accounting. Fused add + RMSNorm + Q8_1 and SwiGLU / GeGLU + Q8_1 kernels; multi-projection MMVQ. `src/primo/`: the Primo round-major prefill kernels. Partial-VRAM fixes in `strata`. New parity suite `poly_opt_kernels_test`. | Part II, sections 7 to 11 |
| 28 Nov | `b694fbb`, Qwen3.8-Flash-Next prefill (13 files) | `strata`'s prefill: `src/prefill/moe_fused_iq.cu`, `prefill.cpp` and `kernels.cu`, direct file reads (`src/platform/direct_file.cpp`), the PLE reader, and the front end's route rules (`frontend/engine_route.hpp`, `route_test`). | No section names this commit. Part III's baseline `2ae24da` is not a commit on `main`. |
| 30 Nov | `8d414e8`, QFN 2K+ and Inkling 2 Mini 1K+ prefill (21 files) | Fused int8 small-prompt path, hybrid `moe_fused_iq` tiles, INT8 tensor-core prompt attention on sm_80+ by default, GDN / QSA kernel fusion, `STRATA_AUTO_RAM_BUDGET`. Windows: a 1,024 MiB WDDM reserve on cards of 15 GiB or more, and split `read_direct` runs. Steam Deck: the cache complement and refill ring stay pageable. Inkling 2 Mini: native IQ1_S / IQ3_S MMQ and decode kernels, fused prefill kernels. New `gr_upmix_parity`. | Part III, sections 12 to 18 |
| 2 Dec | `6109371`, Round 2 and Round 3 (53 files) | Default-on `STRATA_SLOTS_WARP` on CUDA, host-grouped expert slots (`MmvqSlotsGrouped`) on CUDA and HIP Wave32 DP4A, per-layer `moe_card` graph replay on partial-VRAM tiers, Inkling 2 DSpark verify at n = 8 to 16, `STRATA_PLE_BATCH=1` by default and `STRATA_RAM_ADAPT=1` on low-VRAM tiers for Qwen3.8-Flash-Next. Front end: the Inkling 2 chat parser recovers malformed blocks (`frontend/chat-inkling.cpp`), with `chat_inkling_test` in `make test`. | Sections 19 and 20 |

- **Not in `main`:** `RESULTS.md` Part I describes branch `converge/phase1`, whose commits are not in this repository.
  Its Primo kernels came in with `0c233ec`. Its single-engine routing did not: the front end still runs Qwen3.8-Flash-Next
  (`qwen4exp`) on `strata` (`strata_only_arch` in `frontend/engine_route.hpp`).
- **Evidence files not in the tree:** `RESULTS.md` linked 72 files that are not in the repository: 15 PNG graphs, 19
  `.log` files (`.gitignore` drops `*.log`) and 38 JSON files. On 2 December 2026 those 108 links were removed. The
  file names stay as plain text, with the log line numbers the links pointed to, and no number in `RESULTS.md` changed.
- **The two benchmark harnesses** (`proofs-and-benchmarks/verify_round3.mjs` and `verify_round3_wsl.py`, from
  `6109371`) are the one exception to "no Python in the tree" above. They are evidence, run by hand against a built
  engine. Nothing in the build or `make test` runs them.
- **Not checked by this record:** none of the four commits was built or run in the cloud box, which has no CUDA
  compiler. `make test` passes on `6109371`.

### Pro-Strata's own version number, 0.1.0 (2 December 2026)

`CMakeLists.txt` line 11 now reads `project(strata VERSION 0.1.0 ...)`, for Pro-Strata's first release, v0.1.0. It
read 0.1.45, the PolyStrata engine version this fork started from, so every program printed upstream's number. The
value becomes `STRATA_VERSION`: what `strata --version` and `strata-dsv41 --version` print, and the `engine=` field of
`strata-poly`'s and `strata`'s start lines.

- **Saved conversations.** The version is part of a saved conversation's fingerprint (`session_config_fingerprint` in
  `src/core/conversation_file.cpp`; `slot_identity` in `src/dsv41/ds4_model.cu`). A file saved by a 0.1.45 build is
  refused by a 0.1.0 build with "saved with another engine configuration (config fingerprint differs)", and the engine
  keeps serving. That is the same rule as at every upstream version change.
- **Version numbers elsewhere.** The 0.1.4 to 0.1.45 in code comments and in `docs/` are upstream's releases, where a
  default or a measurement changed. They stay as written, so from here on an 0.1.x number in the tree means
  upstream's release unless it says Pro-Strata.

## UnbiasedStrata

## Sources

| What | Where | Version |
| --- | --- | --- |
| Engines (`strata`, `strata-poly`), tools, docs | https://github.com/VecSzn/PolyStrata | tag `v0.1.45-poly.1`, commit `d0cd84dc6bd009d1d9e2191e4e28cc76b80f1ee3` |
| ggml, llama, common, mtmd, cpp-httplib | https://github.com/robertkarl/llama.cpp, branch `UnbiasedStrata`, as the submodule `third_party/llama.cpp` | commit `385445fad49e42fa718b5e1f71668f35b7a08559`: ggml-org `3cf03257f219afbe7334045ff7c6a06ac68c627d` (the commit upstream pins) plus the six parser commits below |
| DeepSeek-V4.1 engine (`strata-dsv41`: `src/dsv41`, `include/strata/dsv41`, `tests/dsv41`, `tools/dsv41`, `data/dsv41`, `tools/trellis/tqenc.*`), the trellis and `iq*x_rows` CPU kernels it needs | https://github.com/Niko1221/Strata | tag `v0.2.4`, commit `96ca4383` (2026-10-24); see "DeepSeek-V4.1 engine" below |
| llama.cpp's DeepSeek V4.1 chat template detection and DSML parser | https://github.com/ggml-org/llama.cpp pull 30817, head `b72050d0` | the `common/chat.cpp`, `common/chat.h`, `common/parsers/deepseek.cpp` hunks only, as commit `44072a1` on the submodule branch `deepseek41-parser` (on `385445f`) |
| Inkling 2 Mini's graph, which `src/poly/inkling2*` computes and `src/poly/inkling_ref.cpp` writes out | https://github.com/ggml-org/llama.cpp pulls 32217, 32429, 32657, 32669, 32694, 32704 (`src/models/inkling2.cpp`, `inkling2-loop.cpp`) | master as of 21 November 2026 |
| Inkling's picture encoder (`inkling2v`): `frontend/mtmd/models/inkling2v.cpp` and the `inkling2v` blocks of the marked copies in `frontend/mtmd/` | https://github.com/ggml-org/llama.cpp master, commit `19bc41dbb4` (`tools/mtmd`) | adapted to the submodule's mtmd; the submodule is unchanged |
| llama.cpp's Inkling chat parser and `tojson(sort_keys=true)`: `frontend/chat-inkling.cpp`, the marked copies `frontend/chat.cpp` and `frontend/jinja-value.cpp` | https://github.com/ggml-org/llama.cpp commits `4ddf2b9470` (pull 32381) and `e1925b3695` (pull 32366) | adapted to the submodule's tree; the submodule is unchanged |

Commit `0197ae86` ("Import PolyStrata v0.1.45-poly.1 (d0cd84dc) unmodified") is the upstream tree, every tracked
file, with the same tree hash as upstream's commit. `git diff 0197ae86 HEAD` is the whole story of this fork;
`git diff 0197ae86 HEAD -- src include` is every change to the engines.

The history before that commit is UnbiasedStrata 1, a fork of Niko1221/Strata 0.1.39, ended at the tags
`unbiasedstrata-1` and `unbiasedstrata-1-muse-spark-native`.

## Rules

A thing is removed only when it (1) reaches the network during setup, build or start-up, (2) puts Python
between a request and a token, (3) breaks or complicates the one-command build, or (4) is marketing.
Everything else stays, built or not. Engine changes are bug fixes for the target (Linux x86-64, one NVIDIA
GPU, Pascal or newer, CUDA 12.x), each recorded below with the file, the reason and the measurement.

## Build (`CMakeLists.txt`, `Makefile`, `.gitmodules`, `.gitignore`)

- **ggml from the submodule, not a fetch.** `STRATA_GGML_DIR` defaults to `third_party/llama.cpp` and the
  configure stops with the `git submodule update --init` line if `ggml/CMakeLists.txt` is missing. Upstream's
  `FetchContent` of llama.cpp (the only network access of its build) is deleted. The three later
  `if(STRATA_GGML_DIR)` blocks are unchanged; their `else()` branches are now dead. `.gitignore` no longer
  ignores `/third_party/llama.cpp*`.
- **llama.cpp changes are commits on a fork, not configure-time patches.** The submodule points at
  robertkarl/llama.cpp, branch `UnbiasedStrata`: ggml-org `3cf03257` plus the two commits under "Changes to llama.cpp"
  below. Until 2026-10-19 the same changes were `patches/*.patch`, applied to the submodule's working tree by CMake at
  configure (UnbiasedStrata 1 did it in `make` and in CMake both), which left the submodule dirty after every build and
  meant the pinned commit alone did not name the sources compiled. The pin now does; `git status` is clean after a build.
- **llama.cpp's libraries for the front end.** A second `add_subdirectory` of the submodule with
  `LLAMA_BUILD_COMMON` and `LLAMA_BUILD_MTMD` on and tests, tools, examples, server, app, UI, prebuilt UI,
  OpenSSL and llguidance off. It reuses the ggml targets configured above. Gated by `STRATA_FRONTEND` (default on),
  not by CUDA, so the front end also builds on a machine without a GPU.
- **The front end, `unbiased-strata`.** Seven of llama.cpp's `tools/server` files are compiled into a static library
  (`server-http`, `server-queue`, `server-task`, `server-common`, `server-chat`, `server-schema`, `server-stream`),
  unmodified from the submodule except `server-task`, built since 21 November 2026 from `frontend/server-task.cpp`, a
  copy with its parse-drop log lines changed (see above): the HTTP layer, the task queue, the OpenAI request and
  result types, SSE framing, the request schema. The eighth, `server-context.cpp`, is bound to `llama_context` and
  is replaced by
  `frontend/strata_context.cpp`, which runs the engine as a child process over its line protocol (`docs/BACKENDS.md`)
  and uses a vocab-only `llama_model` for tokenizing, the chat template and the output parsers. `server-http.cpp`
  references the web UI's asset table (`ui.h`, generated by `tools/ui` at build time, which downloads); `frontend/
  ui_stub/` provides an empty one. No patch to llama.cpp was needed for this; the undocumented internal API of
  `tools/server` is used as it is at the pinned commit.
- **`Makefile`.** `make build` configures once and builds `strata`, `strata-poly`, `strata_kq` and `unbiased-strata`
  into `build/bin/`, not upstream's `all`, which also builds about 70 parity and bench programs. `make frontend`
  builds the front end alone without CUDA into `build-frontend/`; `make test` builds and runs the front end's tests
  there against a fake engine (`frontend/tests/`): the adapter's cases and the HTTP surface a coding agent touches.
  The nvcc check applies only to the `build` and `configure` goals.
  `CUDA_ARCHS` defaults to `61;75;86;89`; an arch below 75 adds upstream's `STRATA_EXPERIMENTAL_SM60`
  (upstream's default is `120`, which needs CUDA 13). `PORTABLE=1` gives the AVX2 baseline instead of
  `-march=native`. One GCC for the C, C++ and nvcc host sides: the Makefile probes `g++-15`, `g++-14`, ... with
  `nvcc -ccbin` and passes the newest accepted one as `CMAKE_C_COMPILER`, `CMAKE_CXX_COMPILER` and
  `CMAKE_CUDA_HOST_COMPILER`. Without that, on a box whose default `g++` is newer than nvcc accepts (Debian 13 with
  CUDA 12.4: GCC 14 against a GCC 13 limit), the C++ files were compiled by GCC 14 and the CUDA files by GCC 13, and
  `strata` failed to link on `__cxa_call_terminate` (upstream's installer handles the same case, its #1645).
  `HOSTCXX=/usr/bin/g++-13` overrides the probe.

## Front end behaviour (`frontend/`), where it differs from llama-server or from upstream's server

Recorded here because a client written for one of the two may notice.

- **`/health`** returns llama.cpp's `{"status": "ok", "busy": ...}` plus upstream's `"service": "strata"`,
  `"loaded": true`, `"model"`, `"max_context"` (commit 453d3015). Upstream's `tools/strata_bench.py` refuses a server
  without the first two; the first step-9 fork arm was lost to that
  (the step-9 record's README; records are in history at 7551f138, `bench/unbiased/`).
- **Streams always end with a usage chunk** (empty `choices`, `usage`, `timings`), as upstream's server does,
  whether or not the client sent `stream_options.include_usage`; llama-server sends it only on request (96f4ef1f).
  Same reason: the bench client reads `prompt_tokens` from it.
- **One slot.** Requests are served one at a time in arrival order, as upstream's server does with one engine.
- **No constrained decoding.** `response_format` and tool schemas are parsed and used for output parsing, not
  enforced at the sampler, because the engine samples; logged once per such request.
- **Pictures are encoded in the front end** (`--mmproj FILE`, commit 71886db0 and after): llama.cpp's mtmd runs the
  projector and the front end writes upstream's `SVE1` record file and sends `GENI … image_pad=<id> <file>`, the
  protocol upstream's Python server spoke to `strata-vision`. Projector width is checked against the model's
  embedding width at start. The default row budget is upstream's installer's (300 on the CPU, 1024 on the GPU;
  `--image-max-tokens` overrides). The encoder runs on the CPU: the front end's ggml is built without CUDA, and
  `--mmproj-gpu` is refused when ggml has no GPU device (17e27213). Measured in
  2026-10-18 on the A6000 (record in history at 7551f138).
- **`--sse-ping-interval`** is llama-server's (default 30 s); the measured Flash-Next runs used 10.
- **SIGTERM exits 1**, not 0, after stopping the engine: the engine child dies with the process group and the front
  end reports it as an engine death with an empty message. Open; matters only to a service manager.
- **Default `min_p`** is llama-server's 0.05 when a request omits it; upstream's server sends none. pi sends 0.

## Changes to llama.cpp (robertkarl/llama.cpp, branch `UnbiasedStrata`)

Six commits on top of ggml-org `3cf03257`; `git -C third_party/llama.cpp diff 3cf03257 HEAD` is exactly these.

- `9547d8d` (`common/parsers/qwen3-coder.cpp`): the Qwen3-Coder
  tool-call grammar accepts a call's arguments in any order. Upstream takes the required ones first and the
  optional ones after; Qwen3.8 Flash-Next often writes the optional ones first (`limit`, `offset`, `path`), and
  because the grammar's tool-call group is optional and has no end anchor, such a call was dropped silently:
  the client got `finish_reason=stop` and an empty answer (UnbiasedStrata 1, 2026-10-08, REGINA-104). Qwen3.6's
  template routes to the same parser. Carried over from UnbiasedStrata 1 unchanged.
- `a6de9af` (`common/chat-auto-parser-generator.cpp`, `common/parsers/deepseek.cpp`): the same for every
  template the auto-generated PEG grammar serves (DeepSeek V4 Flash's DSML, GLM 5.3 Flash's `<arg_key>` form, and
  the rest). Upstream accepts the required arguments only in the schema's order, which holds when its own sampler
  is constrained by the grammar; this engine samples unconstrained, and both models wrote `content` before `path`
  for a `write` tool that declares `path` first, so a finished, well-formed call was reported to the client as
  "output does not match the expected peg-native format" (PLAN.md step 13, 2026-10-19, USTRAT-7). Whether every
  required argument is present is left to the tool, as upstream already leaves it for optional-only tools.

- `1421694` (`tools/server/server-task.cpp`): a partial re-parse that reports fewer tool calls than the previous
  one no longer throws (the request died with a 500 mid-stream, "Invalid diff: now finding less tool calls!"); the
  previous message is kept, nothing is emitted for that token, and the raw generated text is logged. A non-partial
  parse failure returns the raw text as content instead of failing the request (issue #17, 2026-10-20).
- `638a7e2` (`common/parsers/qwen3-coder.cpp`, `tests/test-chat.cpp`): the Qwen3-Coder grammar skips a stuttered
  `</parameter>` close tag. Qwen3.8 Flash-Next Coder IQ1_M, sampled without the grammar, wrote the tag twice before
  `</function>` in 7 of 673 requests of a BBW run (2026-10-20); each one failed the whole call and, through the diff
  check above, the request. The value still ends at the first close. Test in the Qwen3-Coder section of test-chat.
- `4174b21` (`common/parsers/qwen3-coder.cpp`, `tools/server/server-task.cpp`, `tests/test-chat.cpp`): the same
  shard also leaves a blank line between the last `</parameter>` and `</function>` (memcached-bisect-deep,
  2026-10-21); the grammar now skips blank lines between arguments and before `</function>` and `</tool_call>`.
  And the final, non-partial parse gets the same guard as the partial one: when it finds fewer tool calls than were
  streamed, the streamed calls stand (arguments as last parsed) and the raw text is logged, instead of the diff
  check throwing and the request ending in a 500 after the hold-delta guard had kept it alive. Two blank-line cases
  in test-chat.
- `385445f` (`common/parsers/qwen3-coder.cpp`, `tests/test-chat.cpp`): the third shape (prime-frontend, 2026-10-21):
  `</content>` and `</invoke>` after the real `</parameter>`, a blank line, `</parameter>` again. The stuttered-close
  rule becomes general: any close tag that is not `</function>` or `</tool_call>` is skipped between arguments.
## Engine source (`src/`, `include/`)

No changes: `git diff 0197ae86 HEAD -- src include` is empty (checked 2026-10-18). The engines measured in step 9 are
these sources built in this tree; their binaries differ from upstream's build of the same sources, and the step-9
record says so where it matters.

Step 12 (harness `bench/correctness/`; record in history at 7551f138, `bench/unbiased/correctness/`; 2026-10-18) checked these builds against llama.cpp `3cf03257`: upstream's
parity programs that cover the kernels in use (38 pass, `poly_expert_parity` fails its own bound on one UD-Q3_K_M expert),
and teacher-forced per-step distributions on 16 sequences per model (within llama.cpp's own CPU-vs-GPU spread on every set
and arm). Two upstream claims did not hold and are not repeated here: the draft block is not bitwise inert above 4-token
windows, and `strata`'s output is not reproducible across starts unless the expert cache is pinned. Tickets USTRAT-1 to 5.

One test-only hunk since (2026-10-19, correctness checks of DeepSeek V4 Flash and GLM 5.3 Flash): `src/poly/main.cpp`
`--tokens`, `--eos-ids` and `--follow` accept `@FILE` (the comma-separated ids read from that file), because a 31K-id
list is over Linux's 128 KiB single-argument limit. `tools/qwen35/q36_llama_dump.cpp` (upstream's llama.cpp-side parity
program, not part of the build) takes the same `@FILE` for `--tokens` and `--force`. Nothing on the serve path changes.

## DeepSeek-V4.1 engine (`src/dsv41`, from Strata v0.2.4)

Added 2026-10-24 to run DeepSeek-V4.1-Flash-1017 (ISTA-DASLab's GSQ-RCO GGUF sets) on the A6000 VM. Neither engine of
this fork reads a `deepseek41` GGUF (`strata-poly` knows `deepseek4`, V4 Flash), and the pinned llama.cpp predates the
architecture, so the engine is upstream Strata's third one, `strata-dsv41` - itself a port of Project Maya's `maya-ds4`
(MIT; `third_party/project-maya/NOTICE.md`, the vendored EXL3 / sampler / window kernels under `src/dsv41/vendor/`).

- **Taken unmodified from Niko1221/Strata `v0.2.4` (96ca4383):** `src/dsv41/`, `include/strata/dsv41/`, `tests/dsv41/`,
  `tools/dsv41/{pack_gguf,smoke,tune}.py`, `data/dsv41/` (the shipped hot-expert profiles), `tools/trellis/tqenc.{cpp,hpp}`
  (the tests' encoder), `third_party/project-maya/`, `third_party/ggml/ggml-common-tq.h`, and upstream's `docs/DEEPSEEK41.md`
  (rewritten for this fork afterwards). `diff -r` against the tag's tree is the check.
- **`src/kernels/cpu` and `include/strata/kernels/cpu`:** upstream's `iq_avx2.{cpp,hpp}`, `iq_avx2_rows.inl`,
  `iq_avx512.{cpp,hpp}` replace this fork's v0.1.45-poly.1 copies - they add the engine's CPU lane rows `iq256x_rows` /
  `iq512x_rows` (ggml's float order, so a token's dot is ggml-cpu's bit for bit) and, upstream states, leave `iq256_*` /
  `iq512_*` as they were (`iq_avx2_parity` is the check here) - and the trellis CPU lane `tq_cpu.{hpp,cpp}`,
  `tq_avx2.cpp`, `tq_avx512.cpp`, `tq_states.hpp`, `tq_computed.hpp` is new in `strata_kernels_cpu`. `expert_layout.hpp`
  stays at layout version 4: upstream's 5 only adds Hadamard-folded packs, which nothing here makes or reads.
  `iq_avx512.cpp` is built with `-mavx512vpopcntdq -mbmi2` as upstream does (`iq512x_rows` uses them).
- **`CMakeLists.txt`:** upstream's `strata-dsv41` block as it is, but ggml.h / ggml-cpu.h come through
  `strata_kernels_cpu`'s `ggml-cpu` link from the submodule (no FetchContent, rule 1), and the option is turned on by the
  `Makefile` (`STRATA_BUILD_DSV41=ON`; `strata-dsv41` is in `TARGETS`). The engine is compiled with
  `STRATA_DSV41_TQ_CPU=1`, the ggml-cpu lane the IST-DAS sets' experts beyond VRAM run on.
- **Not taken:** upstream's `setup.py` / `strata launch` plumbing (rules 1 and 2), the signed engine-package feed, the
  Python server's `serve/dsml.py` (this fork's front end parses DSML with llama.cpp's `common/parsers/deepseek.cpp`,
  below) and the fixture template `serve/fixtures/deepseek41/chat_template.jinja` (the GGUF's own template is used).
- **Serving:** the front end starts it like the other two, `--engine strata-dsv41 -m <shard 1> ... -- --pack <pack>
  --max-context N --dspark auto`; `--serve` is added. Its line protocol is the one `frontend/engine.hpp` speaks
  (`READY`, `INFO`, `T`, `DONE`, `ERR`); its extra `STAT` and `NOTE` lines are ignored as `OTHER`. The front end's
  vocabulary load falls back to the `general.architecture` override (USTRAT-6's path) because the pinned llama.cpp
  does not know `deepseek41`.

## Removed

Each entry names the rule above that it satisfies.

- **Rule 1, installers and downloaders:** `setup.py` (8,223 lines: hardware detection, pip, CUDA, llama.cpp zips,
  prebuilt engines from GitHub releases, model files from Hugging Face or ModelScope, pack and MTP orchestration,
  run-config JSON, start), `setup.sh`, `SETUP.bat`, `START-HERE.bat`, `UPDATE.bat`, `update.sh`, `Dockerfile`,
  `docker-entrypoint.sh`, `.dockerignore`, `flake.nix`, `flake.lock`, `requirements.txt` (replaced by
  `tools/requirements.txt`: numpy and regex, for the offline tools only), `conftest.py` (pytest root for
  `setup.py`'s tests), `tools/strata_mcp.py` (an installer driven over MCP), `tools/image/` (stable-diffusion.cpp,
  Vulkan SDK and model downloads), `tools/hip/package_windows.py` (AMD nightly wheels), and their tests
  (`tools/test_setup_*.py` with two golden JSONs, `test_strata_mcp.py`, `test_qimage.py`,
  `test_docker_entrypoint.py`, `test_poly_prebuilt.py`). The jobs of `setup.py` that were not downloads (choosing
  engine flags per card, RAM and context) become documented flags in `README.md`.
- **Rule 2, Python in the serving path:** `serve/` (92 files, 33.9k lines: the HTTP server with the OpenAI,
  Anthropic and Responses dialects, the jinja2 chat templating, the Python tokenizer path, the per-family
  reasoning and tool-call parsers, MCP, structured output, replicas, Prometheus, the hardware monitor, the web
  UI and 58 test files) and `polystrata.py` (the terminal front end, which imports `serve/`). Replaced by the C++
  front end in `frontend/`, built from the pinned llama.cpp's `common`, `mtmd`, `cpp-httplib` and the
  engine-agnostic files of `tools/server`. The engines' stdin/stdout protocol is unchanged.
- **Rule 4, marketing:** the six translated READMEs (383 KB), `docs/media/` (12 MB: a 9.6 MB demo video still,
  a 1.8 MB GIF, the figure SVGs and their generator), `.github/` (issue and PR templates), `SECURITY.md` (the
  upstream project's advisory process) and `AGENTS.md` (contributor notes for upstream's tests and installers).
  `README.md` is rewritten for this fork (PLAN.md step 10); the fork's model-file record is `docs/MODEL-FILES.md`,
  its measurements are the "Measured" section of `README.md` (records in history at 7551f138).
- **Documents only removed components (decided 2026-10-17):** `docs/INSTALL.md`, `AI_SETUP.md`, `MCP_SERVER.md`,
  `IMAGES.md`, `LLAMA_SWAP.md`, `COMMUNITY_BENCHMARKS.md`, `FAQ.md`; `chat.py` (a terminal client) and
  `tools/calibrate.py` (imports `setup` and `serve.server`), with their tests.
- **Scripts that imported removed modules (decided 2026-10-17):** the engine gate scripts that drove the engine
  through the Python server's `StrataEngine` class (`tools/batch_groups_cache_test.py`, `cancel_park_test.py`,
  `conversation_cache_*.py`, `conversation_restore_speed.py`, `logit_bias_english_example.py`,
  `logit_bias_http_probe.py`, `session_pressure_test.py`), `tools/strata_bench.py` with `bench.sh` and `BENCH.bat`
  (one helper from `setup`), `tools/make_poly_release.py`, and the tests that imported `setup` or `serve`
  (`test_mtp_fetch.py`, `test_shards.py`, `test_strata_tokenizer.py`, `test_effort_end_args.py`,
  `test_research_run.py`, `test_benchmark_prompt.py`, `test_dll_closure.py`, `test_windows_amd_gpu.py`, the
  `test_conversation_cache_*` and `test_strata_bench.py`). Upstream's copies run against upstream.
- **Per-machine results and logs (decided 2026-10-19):** upstream's `bench/results/` (23 MB, one directory per
  community machine) and the fork's own `bench/unbiased/` run directories (57 MB). A result from one machine is a
  record, not source; the numbers that matter are in `README.md` "Measured", and the directories are in history at
  7551f138. `bench/` keeps what is reusable: `bench_vs_llama.py` with `profile_corpus.json`, the kernel probes, and
  `bench/correctness/` (the step-12 harness, moved from `bench/unbiased/correctness/scripts/`).
