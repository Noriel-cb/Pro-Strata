<p align="center">
  <img src="docs/media/pro-strata-logo.svg" alt="Pro-Strata logo" width="420">
</p>

<p align="center">
  <a href="#cache-bias-speed-vs-accuracy">Cache bias</a> ·
  <a href="#build">Build</a> ·
  <a href="#the-engine-follows-the-model-file">Engine</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/MODELS.md">Models</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/HOW_IT_WORKS.md">How it works</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/TROUBLESHOOTING.md">Troubleshooting</a> ·
  <a href="https://github.com/Noriel-cb/Pro-Strata/blob/main/UPSTREAM.md">Changes from upstream</a>
</p>

# Pro-Strata

Pro-Strata (PROMPIT + Strata) runs large mixture-of-experts models on small machines: realistic gaming PC hardware,
handhelds and laptops. Experts that do not fit in VRAM stay in RAM or on the SSD, and the most-used ones stay on the
GPU. It is a fork of [UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata), which builds on
[PolyStrata](https://github.com/simplexai-labs/PolyStrata) and [Strata](https://github.com/Niko1221/Strata). The
engines are their work; every credit is in [ACKNOWLEDGEMENTS.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/ACKNOWLEDGEMENTS.md).

Hardware support is based on hardware at hand. More coming soon.

## Programs

| Program | Role |
| --- | --- |
| `unbiased-strata` | Front end: llama.cpp's OpenAI-compatible server, running an engine as a child process |
| `strata-poly` | Main engine; reads a GGUF in place |
| `strata` | Strata's engine, for Qwen3.8-Flash-Next |
| `strata-pack` | Packs a Qwen3.8 GGUF for `strata` (upstream's `iq_pack.py`, in C++) |
| `strata-mtp` | Turns Qwen3.8's MTP draft layer into `strata`'s draft files (upstream's `mtp_pack.py` and `mtp_rt.py`, in C++) |
| `strata-dsv41` | DeepSeek-V4.1 engine, from Project Maya |

**`strata-poly` models:** Qwen3.5/3.6 MoE and models built on it (Ornith 1.5, Tiel Coder, Clover, MiniCPM-V 4.7), GLM 5.3
Flash, Gemma 4, DeepSeek 4, LFM2 MoE, Flint 40B-A2.5B, Kolibri 1, and Inkling 2 Mini (text and pictures; Windows with
CUDA, Linux with CUDA, the Steam Deck with HIP). Per model: [docs/models](https://github.com/Noriel-cb/Pro-Strata/tree/main/docs/models).

**Targets:** Linux x86-64 with an NVIDIA GPU (CUDA 12.x, Pascal or newer), or AMD through HIP, including the
[Steam Deck](https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/AMD_HIP.md#steam-deck-gfx1033-van-gogh-apu-pro-strata).

## Cache bias: speed vs. accuracy

`--cache-bias F` adds F to the router score of every expert already in VRAM, so tokens lean towards experts that need
no fetch. Writing gets several times faster, but a token can now get an expert the model would not have picked, so the
answers move. Off by default. The lever is PolyStrata's (`STRATA_ROUTE_PRIOR` in `strata`, `--cache-bias` in
`strata-poly` for Qwen3.5/3.6 MoE); Pro-Strata's front end passes it on to `strata` for Qwen3.8-Flash-Next.

Measured on Unsloth's Qwen3.8-Flash-Next UD-IQ3_XXS (83.6 GB, mostly read from the SSD), 5 runs per level. Machine: RTX
3080 20 GB, Ryzen 7 7800X3D, 14 GB of RAM (WSL's limit; the PC has 32 GB DDR5), Samsung 990 PRO 1 TB NVMe SSD,
Windows 11 with WSL2 Ubuntu 26.04.

<p align="center">
  <img src="docs/media/cache-bias-speed.svg" alt="Writing speed by cache bias: 16.1 tokens/s at bias 0, 44 at bias 1, 97 at bias 3, as the expert-cache hit rate rises from 76.5% to 99.8%; higher is better" width="100%">
</p>

<p align="center">
  <img src="docs/media/cache-bias-score.svg" alt="Answers right of 50 by cache bias: 48 at bias 0 through bias 1, then falling to 25 at bias 3; higher is better" width="100%">
</p>

- **Bias 1 is the sweet spot:** ×2.7 faster, no measured loss.
- **1.5** gives ×3.6 for about one answer in 50.
- **From 2 the answers fall:** 42 of 50 at 2, 25 at 3. Word reversal and multiplication go first.
- **Spot checks miss it:** 7 quick checks still pass at 1.5 and 6 of 7 at 2, so test before you pick a level.
- **Prefill gains little:** 10 to 20% at 4K tokens, at most 7% at 20K.

<p align="center">
  <img src="docs/media/cache-bias-answers.svg" alt="Share of answers right by question type and cache bias: word reversal and multiplication fall first, primes and unit conversions last" width="100%">
</p>

<details>
<summary><b>How it was measured, and every number</b></summary>

| Item | Detail |
| --- | --- |
| **Machine** | RTX 3080 20 GB (also driving the display), AMD Ryzen 7 7800X3D, Samsung 990 PRO 1 TB NVMe SSD |
| **RAM** | 14 GB: WSL's limit, so all Pro-Strata could use. The PC has 32 GB DDR5 (2 × 16 GB at 4800 MT/s), and Windows kept the rest. |
| **OS** | Windows 11 Home (build 26300) with WSL2 Ubuntu 26.04; NVIDIA driver 616.56 |
| **Model** | Unsloth's Qwen3.8-Flash-Next UD-IQ3_XXS (83.6 GB, on the WSL disk on that SSD), its projector, and Unsloth's MTP draft layer `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` |
| **Launch** | `--max-context 32768 --kv q8_0 --threads 12 --tail-skip 0 --vram-reserve-mib 1024`, `--mmproj`, `--draft-model`, plus `--cache-bias F` |
| **Speed run** | A fresh load; two short prompts (512 tokens each, all thinking); prompts of 4K, 20K and 30K tokens; the 7 quick checks (thinking off). Temperature 0, seed 1. |
| **Answer test** | 50 questions with computed answers, thinking off: 12 multiplication, 6 each of word problems, clock times, sorting, letter counts and unit conversions, 4 primes, 4 word reversals. |
| **Order** | Low to high, then high to low, alternating (bias 2.5 joined after the first speed pass). Bias 0 runs twice per speed pass, to show run-to-run drift. |
| **Date** | 18 November 2026 |

Speed, median (lowest-highest), tokens/s. The 30K prompt reuses the 20K one from the cache, so prefill is shown at 20K:

| Bias | Writing from a short prompt | vs bias 0 | Writing after a 30K prompt | 20K prefill | Expert-cache hit rate |
| --- | --- | --- | --- | --- | --- |
| 0 | 16.1 (14.8-17.1) | ×1.0 | 14.0 (12.5-14.5) | 478 (440-481) | 76.5% (75.5-76.5) |
| 0.5 | 30 (29-32) | ×1.9 | 36 (32-37) | 477 (454-487) | 89.4% (88.8-89.7) |
| 1 | 44 (42-47) | ×2.7 | 55 (48-57) | 485 (459-504) | 94.7% (94.5-95.0) |
| 1.5 | 58 (49-61) | ×3.6 | 69 (63-82) | 496 (446-508) | 97.3% (97.1-97.4) |
| 2 | 73 (69-76) | ×4.5 | 80 (77-86) | 503 (475-507) | 98.7% (98.5-98.7) |
| 2.5 | 80 (78-82) | ×5.0 | 96 (88-102) | 499 (496-511) | 99.4% |
| 3 | 97 (92-110) | ×6.0 | 107 (88-108) | 509 (505-516) | 99.8% (99.7-99.8) |
| 0, run again | 16.1 (14.9-16.8) | - | 12.9 (11.9-15.1) | 476 (456-479) | 76.1% (74.9-76.5) |

Answers. "Same output" counts the outputs, of 12, that match the same pass's bias 0 byte for byte; bias 0 run again
matches only 8, so changed text alone is not a loss:

| Bias | Answer test, right of 50 | The 7 checks | Same output as bias 0, of 12 |
| --- | --- | --- | --- |
| 0 | 48 | 7/7 | reference |
| 0.5 | 48 (48-49) | 7/7 | 5 (4-6) |
| 1 | 48 (47-48) | 7/7 | 4 (4-5) |
| 1.5 | 47 (46-48) | 7/7 | 4 (3-5) |
| 2 | 42 (40-43) | 6/7 (6-7) | 4 (2-4) |
| 2.5 | 30 (30-35) | 4/7 (3-5) | 2 (1-3) |
| 3 | 25 (20-27) | 3/7 (2-4) | 1 (0-1) |
| 0, run again | - | 7/7 | 8 (7-9) |

More speeds, medians, tokens/s:

| Bias | Writing after a 4K prompt | Writing after a 20K prompt | 4K prefill | Writing in the answer test |
| --- | --- | --- | --- | --- |
| 0 | 9.5 | 13.0 | 309 | 12.6 |
| 0.5 | 20 | 34 | 343 | 26 |
| 1 | 37 | 48 | 334 | 52 |
| 1.5 | 57 | 62 | 356 | 76 |
| 2 | 85 | 82 | 371 | 93 |
| 2.5 | 96 | 100 | 372 | 99 |
| 3 | 106 | 101 | 363 | 104 |
| 0, run again | 9.4 | 13.0 | 319 | - |

**Limits:** one machine and one model. The gain depends on the hit rate at bias 0 (76.5% here). The answer test is
short exact tasks with thinking off, not a general benchmark.

</details>

### Why the answers fall

A logging build of Pro-Strata (measurement only, not released) compared, at every routing step, the 10 experts used
with the router's own top 10, during the 50-question answer test. Medians of 3 runs per level. Above bias 0 the router's own top
10 is read on a state that earlier biased picks have already changed, so these numbers track the loss; they do not
prove its cause.

<p align="center">
  <img src="docs/media/cache-bias-route.svg" alt="Why the answers fall: the router's top choice is pushed out 0% of the time at bias 0, 3.4% at bias 1, 19% at 2 and 44% at 3, while answers go 48, 48, 41 and 24 of 50; the weight on substitutes rises from 13% at 0.5 to 38% at 3; medians of 3 runs; lower is better" width="100%">
</p>

- **Substitutes alone cost little:** at bias 1, 94% of routing steps change at least one expert and 19% of the weight
  goes to experts the router did not pick, but its top choice is pushed out only 3.4% of the time, and the answers hold
  (48 of 50, as with the log off).
- **The answers track the top choice:** pushed out 9% of the time at 1.5, 19% at 2, 31% at 2.5 and 44% at 3, as the
  answers go 46, 41, 32 and 24 of 50.

<p align="center">
  <img src="docs/media/cache-bias-learn.svg" alt="The router's own picks found in VRAM, per ten questions: at bias 0 from 47% to 81%, at bias 3 from 40% to 48%; medians of 3 runs; higher is better" width="100%">
</p>

- **At bias 0 the cache learns what the model asks for:** the router's own picks already in VRAM rise from 47% in the
  first ten questions to 81% in the last ten (the 3 runs within a point of each other).
- **At bias 3 it does not:** 40% to 48%. Tokens take the experts already in VRAM, so the cache brings in fewer new ones
  (3,936 over the 50 questions at bias 0, 302 at bias 3) and stops following the model. The hit rate reads 99.8% while
  only 40% of what the router itself would pick is in VRAM.
- **Compare within a block:** every line dips at questions 21 to 30, in every run, so the blocks differ in their
  questions as well as in time.

<details>
<summary><b>How it was measured, and every number</b></summary>

`STRATA_ROUTE_LOG=1` on a local build with a logging kernel: at each routing step (one token at one layer) it compares
the final 10 experts with the router's own top 10, found from the unbiased scores. The launch above, the 50-question
answer test, 3 runs per level (bias 0's first two on 19 November 2026, the rest on 20 November). Writing only; prompt
reading is counted apart. The counts include tokens the MTP draft layer proposed that were then rejected. At bias 1,
with the log off, the build gave the installed engine's answers word for word (50, 50 and 49 of 50 in the 3 runs); with
it on, 49 to 50 of the 50 answers matched the log-off ones, and it wrote about 4% slower (medians).

- **Top choice pushed out:** the router's first expert is not among the 10 used.
- **Any expert changed:** at least one of the 10 differs from the router's own.
- **Weight on substitutes:** the share of a step's mixing weight on experts outside the router's top 10.
- **Router's own picks in VRAM:** of the router's own top 10, the share already in the expert cache; at bias 0 this is
  the hit rate.
- **Experts swapped into VRAM:** experts that entered the expert cache from one question to the next, summed over the
  50.

The hit rate here is over the answer test's short answers, from a fresh load, so at bias 0 it is lower than in the
speed runs above. Medians of the 3 runs, with (lowest-highest) where they differ:

| Bias | Answers right, of 50 | Top choice pushed out | Any expert changed | Weight on substitutes | Router's own picks in VRAM | Cache hit rate | Experts swapped into VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 48 | 0% | 0% | 0% | 66.4% | 66.4% | 3,936 |
| 0.5 | 48 | 0.3% (0.2%-0.3%) | 87% | 13% | 64.9% | 86.0% | 3,936 |
| 1 | 48 (47-48) | 3.4% | 94% | 19% | 62.3% | 94.8% | 3,257 (3,257-3,267) |
| 1.5 | 46 (45-46) | 9.2% (9.2%-9.4%) | 98% | 24% | 58.3% | 98.0% | 2,398 (2,381-2,398) |
| 2 | 41 (41-44) | 19% (19%-20%) | 99% | 29% | 52.0% | 99.2% | 1,478 (1,478-1,490) |
| 2.5 | 32 (30-32) | 31% (31%-32%) | 99.7% | 33% | 45.8% | 99.7% | 766 (766-777) |
| 3 | 24 (20-24) | 44% | 99.8% | 38% | 40.3% | 99.8% | 302 (302-339) |

Router's own picks in VRAM per ten questions, in the order asked, medians of the 3 runs:

| Bias | Questions 1-10 | 11-20 | 21-30 | 31-40 | 41-50 |
| --- | --- | --- | --- | --- | --- |
| 0 | 46.7% | 71.2% | 62.9% | 73.1% | 81.3% |
| 0.5 | 48.2% | 69.8% | 61.9% | 70.3% | 77.4% |
| 1 | 47.6% | 67.8% | 60.1% | 66.5% | 72.4% |
| 1.5 | 48.3% | 64.5% | 55.4% | 60.9% | 65.9% |
| 2 | 46.3% | 58.9% | 47.0% | 54.5% | 59.1% |
| 2.5 | 43.1% | 51.8% | 40.4% | 47.8% | 50.6% |
| 3 | 39.5% | 42.7% | 34.3% | 40.8% | 47.5% |

</details>

### With less VRAM

The same RTX 3080, RAM and SSD, with the VRAM Pro-Strata may use held to 16, 12 and 8 GB: the same bandwidth, compute and
power, only fewer experts on the card. Medians of 3 runs per level.

<p align="center">
  <img src="docs/media/vram-speed.svg" alt="Writing speed by cache bias at 20, 16, 12 and 8 GB of VRAM: 16.1, 13.4, 9.5 and 6.4 tokens/s at bias 0, 44, 39, 25 and 11.7 at bias 1; higher is better" width="100%">
</p>

- **The bias still pays on a smaller card:** at bias 1, ×2.9 on 16 GB, ×2.6 on 12 GB and ×1.8 on 8 GB (×2.7 on the whole card).
- **8 GB gains least:** fewer experts fit, so the hit rate rises from 38.5% to only 64% at bias 1 (77% to 95% on the whole card).
- **Prefill halves at 8 GB:** about 210 tokens/s at 20K, against about 420 to 490 on 12 and 16 GB.
- **The answers fall at the same levels:** 45 to 49 of 50 from bias 0 to 1.5 on every limit, then 40 to 44 at 2 and 13 to 22 at 3.
- **6 and 4 GB:** with this launch, 6 GB does not load. With `--kv q4_0` and without the MTP draft layer it does, at 32K
  context: 6.1 tokens/s at bias 0 (5.4 to 6.3 over 3 runs). 4 GB cannot hold the model's dense weights.

<details>
<summary><b>How it was measured, and every number</b></summary>

The launch above at each level, with `--vram-reserve-mib` set from the free VRAM measured before each load so the expert
cache fits the limit; the speed run, then the answer test. The card also drives the display (about 0.7 to 1 GB in use
before each load), which the limit does not count. During requests Pro-Strata's own use went past the limit by up to
212 MiB at 16 GB, 484 MiB at 12 GB and 436 MiB at 8 GB: memory taken after the cache was sized. The 3 runs varied by up
to 5 answers of 50 (8 GB at bias 3: 13 to 18). Run 1 on 18 and 19 November 2026, runs 2 and 3 on 20 November.

Medians (lowest-highest) of the 3 runs, tokens/s:

**16 GB:**

| Bias | Writing from a short prompt | vs its bias 0 | Writing after a 30K prompt | 20K prefill | Expert-cache hit rate | Answer test, right of 50 | The 7 checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 13.4 (13.3-13.9) | ×1.0 | 11.3 (10.6-11.4) | 443 (441-451) | 71.3% (70.4-71.8) | 48 | 7/7 |
| 0.5 | 25 (23-26) | ×1.9 | 27 (24-28) | 452 (451-464) | 85.8% (85.1-86.2) | 49 | 7/7 |
| 1 | 39 (37-40) | ×2.9 | 41 (40-44) | 473 (458-484) | 92.9% (92.1-92.9) | 48 | 7/7 |
| 1.5 | 52 (49-53) | ×3.9 | 61 (59-62) | 493 (461-496) | 96.2% (96.1-96.3) | 49 (47-49) | 7/7 (6-7) |
| 2 | 66 (64-67) | ×4.9 | 77 (76-78) | 485 (480-488) | 98.1% (97.8-98.1) | 44 (42-44) | 6/7 (5-6) |
| 2.5 | 78 (77-86) | ×5.8 | 95 (87-95) | 485 (482-487) | 99.1% | 32 (29-32) | 6/7 (5-6) |
| 3 | 108 (106-110) | ×8.0 | 102 (99-102) | 477 (470-479) | 99.7% (99.6-99.7) | 22 (22-23) | 4/7 (2-5) |

**12 GB:**

| Bias | Writing from a short prompt | vs its bias 0 | Writing after a 30K prompt | 20K prefill | Expert-cache hit rate | Answer test, right of 50 | The 7 checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 9.5 (9.4-10.0) | ×1.0 | 7.2 (7.2-7.5) | 418 (405-425) | 59.8% (58.9-60.3) | 48 | 7/7 |
| 0.5 | 15.9 (15.3-16.4) | ×1.7 | 13.9 (13.7-14.4) | 431 (418-433) | 76.4% (75.8-76.5) | 49 (48-49) | 7/7 |
| 1 | 25 (24-25) | ×2.6 | 28 (27-28) | 426 (416-426) | 86.5% (85.7-86.6) | 47 (45-47) | 7/7 |
| 1.5 | 35 (34-36) | ×3.7 | 39 (38-43) | 420 (415-436) | 92.1% (91.7-92.1) | 45 (45-46) | 7/7 |
| 2 | 47 (46-48) | ×5.0 | 57 (54-58) | 448 (432-457) | 95.4% (95.0-95.5) | 40 | 6/7 (6-7) |
| 2.5 | 61 (59-62) | ×6.4 | 76 (75-79) | 449 (448-450) | 97.7% (97.5-97.8) | 24 (24-29) | 3/7 |
| 3 | 102 (88-106) | ×10.7 | 85 (84-87) | 448 (396-459) | 99.1% (98.9-99.2) | 18 (16-18) | 2/7 (2-3) |

**8 GB:**

| Bias | Writing from a short prompt | vs its bias 0 | Writing after a 30K prompt | 20K prefill | Expert-cache hit rate | Answer test, right of 50 | The 7 checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 6.4 (6.4-6.5) | ×1.0 | 4.7 (4.6-4.8) | 209 (199-216) | 38.5% (36.8-39.0) | 48 | 7/7 |
| 0.5 | 8.9 (8.6-8.9) | ×1.4 | 6.8 (6.8-6.9) | 214 (204-215) | 53.4% (51.3-53.6) | 47 | 7/7 |
| 1 | 11.7 (11.3-12.2) | ×1.8 | 9.5 (8.8-9.8) | 215 (206-216) | 64.4% (62.1-64.7) | 48 (47-48) | 7/7 |
| 1.5 | 15.4 (13.5-15.6) | ×2.4 | 12.8 (12.6-13.4) | 213 (202-214) | 72.5% (68.6-72.5) | 46 | 7/7 |
| 2 | 18.9 (17.5-19.0) | ×3.0 | 16.6 (14.3-16.7) | 213 (206-216) | 77.8% (75.1-77.8) | 43 (43-44) | 6/7 (5-7) |
| 2.5 | 23 (21-23) | ×3.6 | 22 (21-23) | 217 (205-218) | 82.4% (79.3-82.5) | 35 (34-35) | 4/7 (3-5) |
| 3 | 28 (24-30) | ×4.3 | 28 (24-31) | 211 (207-215) | 85.4% (82.8-85.9) | 13 (13-18) | 3/7 |

</details>

### WSL memory and NVIDIA's power setting

Two settings tried with Qwen3.8-Flash-Next at bias 0 and 1 on the same machine:

- **WSL memory at 16 GB instead of 14:** writing from a short prompt was 4% faster at bias 0 and at bias 1; after a 30K
  prompt it was the same at bias 0 and 14% faster at bias 1; 20K prefill moved by 2% either way. Medians of 3 runs each.
  At 18 GB, Windows fell under 3 GB free while the model loaded, and the test's memory guard stopped one of the two
  loads (not run again).
- **NVIDIA's "Prefer maximum performance":** at bias 1 the card still dropped below 1500 MHz in 35 to 52% of samples
  (45 to 51% on the default setting), and writing was 2 to 4% slower: no gain. Two runs each at bias 0 and 1.

## Model all in VRAM: Pro-Strata and llama.cpp

With a model that fits on the card, Pro-Strata's engine for Qwen3.5/3.6 MoE (`strata-poly`) wrote 44% faster than
llama.cpp. It drew more power and ran hotter, but used about 18% less energy per token. Medians of 3 runs per engine.

<p align="center">
  <img src="docs/media/fits-vram.svg" alt="Model all in VRAM: Pro-Strata 179.4 tokens/s at 277 W, llama.cpp 124.5 at 234 W in WSL and 124.8 on Windows; 1.54 and 1.87 J per token; medians of 3 runs; longer is better" width="100%">
</p>

<details>
<summary><b>How it was measured, and every number</b></summary>

Unsloth's Qwen3.6-35B-A3B UD-IQ3_XXS, all 10,496 routed experts in VRAM. Pro-Strata with `--max-context 16384
--threads 12`; llama.cpp 1.0.0 (build 12359) with `-ngl 99 -c 16384` and nothing else. The same prompt for every
engine, temperature 0, seed 1, thinking off; answers of 512 tokens back to back for 3 minutes, each run started after
the card had cooled to 45 °C. GPU board power and temperature from nvidia-smi every 100 ms, not power at the wall. Three
runs per engine, the machine above, on 19 and 20 November 2026. Between the two days the card's clock and fan tuning was reset
to its defaults: on 19 November the fans reached 91 to 100% and the runs peaked at 71 to 75 °C, on 20 November they reached
74 to 88% and the runs peaked at 79 to 82 °C. Speed and power were the same on both days. Longer runs were not measured.

| Engine | Day | Writing, tokens/s | GPU power, mean | Hottest | Fan, highest | Energy per token | Answers of 512 tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pro-Strata (strata-poly), WSL | 19 Nov | 179.4 | 277 W | 75 °C | 100% | 1.54 J | 63 |
| Pro-Strata (strata-poly), WSL | 20 Nov | 178.4 | 276 W | 82 °C | 88% | 1.55 J | 63 |
| Pro-Strata (strata-poly), WSL | 20 Nov | 180.0 | 277 W | 82 °C | 87% | 1.54 J | 63 |
| llama.cpp 1.0.0, WSL | 19 Nov | 124.5 | 232 W | 71 °C | 91% | 1.86 J | 44 |
| llama.cpp 1.0.0, WSL | 20 Nov | 124.3 | 234 W | 79 °C | 74% | 1.88 J | 44 |
| llama.cpp 1.0.0, WSL | 20 Nov | 125.7 | 235 W | 79 °C | 74% | 1.87 J | 44 |
| llama.cpp 1.0.0, Windows | 19 Nov | 122.3 | 228 W | 71 °C | 91% | 1.86 J | 43 |
| llama.cpp 1.0.0, Windows | 19 Nov | 124.8 | 230 W | 71 °C | 93% | 1.84 J | 44 |
| llama.cpp 1.0.0, Windows | 20 Nov | 126.3 | 232 W | 80 °C | 77% | 1.84 J | 45 |

</details>

## Build

```bash
git submodule update --init
make build      # NVIDIA: build/bin/{strata,strata-poly,strata-dsv41,libstrata_kq.so,unbiased-strata,strata-pack,strata-mtp}
make frontend   # the front end alone, no GPU toolkit needed
make test       # the front end's C++ tests, no GPU needed
```

<details>
<summary><b>AMD (HIP), as built for the Steam Deck</b></summary>

`R` is the ROCm SDK root (the Deck uses AMD's ROCm 10.2 "TheRock" SDK).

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

On the Deck, run with `AMD_OPT_FLUSH=0 HSA_ENABLE_SDMA=0` ([why](https://github.com/Noriel-cb/Pro-Strata/blob/main/docs/AMD_HIP.md)).

</details>

<a name="one-engine-for-every-model"></a>

## The engine follows the model file

Give the front end `strata-poly` and a GGUF; it picks the engine from the file, so nothing is set per model. A model
`strata-poly` supports runs there. Qwen3.8-Flash-Next (`qwen4exp`) runs on the `strata` in the same folder, which the
front end sets up itself.

<details>
<summary><b>What the front end does for <code>strata</code></b></summary>

| Step | What happens |
| --- | --- |
| **Pack** | Built with `strata-pack` on first use, in `~/.cache/pro-strata/packs/`, and again only when the model changes (9 s and 1.4 GB on the Steam Deck). |
| **Expert profile** | Taken from `data/` for the model's shape. |
| **Options** | `strata-poly` options are translated, and dropped ones are printed: `--kv q8_0` becomes `int8`, `--lookup 0` turns repeat guesses off, `--cache-bias F` becomes `STRATA_ROUTE_PRIOR=F`; `--tail-skip` and `--vram-reserve-mib` carry over. |
| **Vision** | Given the projector (`--mmproj`), `strata` starts with `--vision`. |
| **Machine setup** | Experts are mapped from the GGUF when RAM is short, and the expert cache is sized from free VRAM (1,200 MiB kept free on a GPU that shares system memory). Each choice prints as `strata auto:`, your own options are kept, and `--no-auto-setup` turns it off. |
| **MTP draft layer** | `--draft-model` with Unsloth's `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` builds `strata`'s draft files with `strata-mtp` on first use (26 s on the Deck) and passes `--mtp --spec 3 --spec-min-p 0.5`. It takes about 840 MiB from the expert cache; `--no-draft` turns it off. |

</details>

## Tight memory for small cards

`--tight auto|on|off` for `strata-poly`, for a small card whose RAM cannot hold the experts the card does not (such as
4 GB of VRAM and 10 GB of RAM for a 12.6 GB model).

| Aspect | Detail |
| --- | --- |
| **What it does** | Turns guesses and expert swaps off, reads prompts in smaller batches that borrow nothing from the expert cache, and maps the experts outside VRAM when they fit in free RAM (otherwise holds the most-used, with 2 GiB left free). |
| **When** | `auto` decides before loading and stays off on integrated GPUs such as the Steam Deck's. Options you give are kept. |

## Removed from upstream

Upstream's Python tools, some tests, the Intel Arc (SYCL) and Apple Metal ports, the monitoring samples and the non-MIT
control vector. [UPSTREAM.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/UPSTREAM.md#pro-strata-from-9-november-2026) lists each and every other
change; UnbiasedStrata's own README is in [docs/history](https://github.com/Noriel-cb/Pro-Strata/tree/main/docs/history).

## Licence and credit

| Item | Where |
| --- | --- |
| **Licence** | MIT: [LICENSE](https://github.com/Noriel-cb/Pro-Strata/blob/main/LICENSE) |
| **Credits and third-party notices** | [ACKNOWLEDGEMENTS.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/ACKNOWLEDGEMENTS.md) |
| **Every name from the upstream histories** | [CONTRIBUTORS.md](https://github.com/Noriel-cb/Pro-Strata/blob/main/CONTRIBUTORS.md) |
| **Model weights** | Not part of this repository; each keeps its own licence. |
