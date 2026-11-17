# Qwen3.8-Flash-Next

Back to [README.md](../../README.md)

**Qwen3.8-Flash-Next** on an NVIDIA or AMD graphics card with 12 GB or more, on Windows or Linux. It also reads pictures. Its engine is the Strata project's, unchanged.

## Pro-Strata on a small machine

*Pro-Strata's section (13 November 2026). The rest of this page is upstream's, written for its installer.*

Give the front end the GGUF itself (the first shard of a split model) with `--engine strata-poly`, as for any other
model: it sees a `qwen4exp` file, makes the pack `strata` reads with `strata-pack` the first time, and starts
`strata` with strata-poly's options translated ([README](../../README.md#one-engine-for-every-model)). Starting
`strata` with a pack by hand still works as before.

Measured on a Steam Deck (16 GB shared memory, the GPU's 1 GB plus up to 8 GB of system memory, a 512 GB SSD; ROCm
10.2, run with `AMD_OPT_FLUSH=0 HSA_ENABLE_SDMA=0`) with Unsloth's UD-IQ3_XXS (83.6 GB, so nearly every expert comes
from the SSD), greedy, a 204- to 236-token Python answer:

| Setting, each line adding to the one above | Writes answers |
| --- | ---: |
| `--mmap-experts --spec 2 --expert-cache 768`, 4K context | 1.04 tokens/s |
| experts read whole on I/O threads (`STRATA_IO_PREFETCH=1 STRATA_IO_PF_AHEAD=0`) | 1.58 |
| tail skip 7 / 6 / 5 (`STRATA_ROUTE_TAIL_SKIP`, strata-poly's `--tail-skip`) | 2.03-2.14 / 2.46 / 2.72 |
| tail skip 4 | 3.00 |
| tail skip 3: a visible slip in the text ("step-by process") | 3.44 |
| the front end's own line, tail skip 4, 32K context, `--vram-reserve-mib 2048` (431 cached experts) | 2.85 |

Tail skip leaves out an expert outside VRAM that a token ranks at place N+1 or later, so it can change answers:
skips 4 to 7 wrote the same answer (its wording moves a little between settings, as it does with FP16 prompt GEMMs or
another context size: "n > 1" in one run, "n >= 2" in another), and 3 made a mistake a reader sees. Things that did not help: more CPU workers (1.30 with 7 against 1.58 with strata's own 3), reading ahead the
experts the next layers might use (1.13: half the reads were wasted at 512 experts a layer), `--spec 4`, a per-layer
cache, and the GPU clock held at 1,600 MHz (2.68 against 2.66 on auto). A cache of 512 against 768 experts cost about
0.07 tokens/s.

Prompts (2,513 tokens): 8.7 tokens/s in chunks of 256, 17.2 in chunks of 1,024, 19.4 with FP16 prompt GEMMs
(`STRATA_HIP_PROMPT_F16=1`: rocBLAS is tuned only for FP16 on this GPU), 27.2 in chunks of 2,048, and 39.7-41 with
`--prefill auto` (one chunk). A 29,342-token prompt in a 32K context was read at 42 tokens/s and answered at 2.7,
with the GPU memory at most 7.5 GB with `--expert-cache auto` and 1,200 MiB kept free; strata's own 700 MiB reserve
let it reach 7.9 GB at 16K, too close to the 8 GB limit, which is why 1,200 is kept free on such a GPU (by the front
end until 14 November 2026, by `strata` itself since: its start-up prints it as `strata auto:`). Set up by `strata`
instead of the front end, the Steam Deck's line wrote the same bytes on five questions, a 2,513-token prompt twice
among them, at the same speeds (12.99-14.2 tokens/s reading it against 13.15-13.41 on the old line, 2.86-4.15
answering; 14 November 2026, the MTP layer, 32K, three builds of the change and the old line, four loads).
With the MTP layer the front end passes a three-token verify window (`--spec 3 --spec-min-p 0.5`) instead of 2,
every draft still checked by the model. On the Steam Deck (reserve 1,024 MiB, three short questions): 4.04-4.22,
3.59-3.62 and 3.56-3.63 tokens/s answering with 2, 4.35, 3.72 and 3.70 with 3 (2-8% faster); 4 was a wash (3.83,
3.98, 3.50; its third guess was right 15 times in 26, 58%). On the RTX 3080 VM (tail skip 3, reserve 1,536): 6.70,
3.22 and 4.81 with 2, 6.93, 3.69 and 5.06 with 3 (3-15% faster), 5.34, 2.93 and 5.07 with 4 (14 November 2026).
The app's 2,048 MiB reserve leaves a smaller cache (336 slots), which lends the prompt path 512-token chunks only:
the same prompt was read at 13.4 tokens/s there (the first word after 37 minutes) and answered at 2.74, with the GPU
memory at most 6.4 GB (13 November 2026).

The attention cache: the front end gives `strata` `--kv int8` unless the options say otherwise, and passes `--kv
q4_0` (keys and values as ggml q4_0 after a 256-point Hadamard rotation) and `--kv k8v4` (keys int8 with one scale
per 64 values, values q4_0 after the rotation) as strata's own (`q8_0` is strata's int8, `fp16` stays). Measured
before the front end took them (15 November 2026; the same line with only `--kv` changed, nine questions, int8 at the
start and the end): on the Steam Deck (the app's line, 32K) int8, q4_0, k8v4 and int8 each got 7 of 7 checks; the
smaller caches left the expert cache 523 and 476 slots against int8's 431, answers were written at the same speeds
(3.32-3.63 tokens/s on the first question, 2.45-2.64 on the 2,513-token prompt's), and that prompt was read at 15.8
tokens/s with q4_0 against 13.1-13.2 (one load each). On the RTX 3080 VM (MTP, `--spec 3`, tail skip 4) all four got
7 of 7; the two int8 loads wrote the same bytes and q4_0 and k8v4 changed the longer answers, as a cache of other
values does; 6,811 and 6,759 slots against 6,709. Then through the front end itself (`unbiased-strata --engine
strata-poly ... -- --kv q4_0`, and `k8v4`, with the MTP draft model): its note named the cache, strata started with
that `--kv`, and each got 7 of 7 (VM, one load each).

Guessing ahead: strata's repeat guesses are on unless `--lookup 0` is given. Asked to repeat a passage word for word,
where every guess is right, it wrote 3.96 and 4.86 tokens/s against 3.07 and 3.05 with guessing off.

The MTP draft layer (13 November 2026): give the front end `--draft-model` with Unsloth's
`mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` (2.8 GB). It makes strata's files of it once with `strata-mtp` (26 s) and passes
`--mtp`; repeat guesses stay on beside it. With a 1,024 MiB reserve (the layer's ~840 MiB comes out of the expert
cache: 406 slots against the app's 336), three greedy questions were written at 4.08-4.15, 3.57-3.59 and 3.58-3.59
tokens/s, against 3.44-3.76, 2.79-2.90 and 3.08-3.09 with the app's line without it, with 74-94% of its guesses
accepted and the GPU memory at most 7.4 GB (6.3 GB without it). Two runs each, in two sessions, each interleaved; a
third setting ran in both and repeated its speeds. The answers are not word for word the ones written without it.
The 29,342-token prompt with the layer (the 1,024 MiB reserve lends 768-token chunks) was read at 17.5 tokens/s and
answered at 3.06 (the first word after 28 minutes), with the GPU memory at most 7.4 GB.

A layer read from a GGUF needs three choices the engine cannot see, and acceptance decided them (greedy, repeats
off, three prompts): eh_proj's two halves taken embedding first (hidden first accepted 0 of 159 guesses); the norms
before it used as stored, since llama.cpp's converter already added 1 to them (59, 92 and 82% accepted, against 52,
83 and 78% with 1 added again); and its hidden-input norm one stream at a time, `--mtp-hnorm stream` (70, 94 and 87%).
The draft vocabulary subset (`data/draft_vocab.bin`, which gives the layer a 217 MiB head of its own) is left out:
the model's own head serves the layer for 3 MiB more instead of 217, and with the cache that leaves it was as fast or
faster
(4.08-4.15, 3.57-3.59 and 3.58-3.59 against 3.89-3.96, 3.65-3.69 and 3.46-3.50, two interleaved runs each) at the
same peak GPU memory.

With the app's 2,048 MiB reserve the layer leaves 3 slots of cache, and it still works: 3.86 tokens/s on the first
question, a 2,513-token prompt read at 19.2 tokens/s, the GPU memory at most 7.2 GB. A reserve that leaves no slot
at all (3,072 MiB with the subset head) took the GPU memory to within 140 MiB of its 8,191 MiB limit within 11 s of
the start in seven of eight loads (a guard stopped the eighth at 7,790); on a GPU that shares system memory `strata`
now stops at the start in that case, as upstream's comment there says it does, and says what makes room. With 2,048
MiB and the subset head (0 slots) it stopped after 41 s, at 6,254 MiB.

## How fast is it?

Measured by the Strata project on two ordinary gaming PCs, with a 32K-token prompt.

<table>
<tr><th>NVIDIA: RTX 5070 (12 GB), Ryzen 5 7600, 64 GB RAM</th><th>AMD: RX 9070 XT (16 GB), Ryzen 9 3900X, 47 GB RAM</th></tr>
<tr><td>

| Size | Writes answers | Reads your prompt |
| --- | ---: | ---: |
| **Q2_0** | 94 tokens/s | 2,650 tokens/s |
| **IQ2_XS** | 79 tokens/s | 2,090 tokens/s |
| **IQ3_XXS** | 62 tokens/s | 1,750 tokens/s |
| **IQ3_S** | 53 tokens/s | 1,620 tokens/s |
| **Coder** | 55 tokens/s | 2,180 tokens/s |

</td><td>

| Size | Writes answers | Reads your prompt |
| --- | ---: | ---: |
| **Q2_0** | 60 tokens/s | 1,160 tokens/s |
| **IQ2_XS** | 52 tokens/s | 1,110 tokens/s |
| **Coder** | 44 tokens/s | 1,420 tokens/s |

</td></tr>
</table>

NVIDIA: Q2_0 with engine 0.1.36, the other rows with 0.1.26 (4K answers, 32K prompts). The full tables are in
[DETAILS.md](../DETAILS.md#speed-measured). A card with more VRAM is faster: an RTX 3090 (24 GB) should write
about 100-140 tokens per second. Long chats and other cards: [speed of each size](../MODELS.md#how-fast-is-each-size),
[community results](../COMMUNITY_BENCHMARKS.md).

## What you need

| | |
| --- | --- |
| **Graphics card** | **NVIDIA** GeForce RTX 20, 30, 40 or 50 series, or **AMD** Radeon RX 7900 XT / XTX, RX 7800 XT / 7700 XT, RX 9060 XT, RX 9070 / 9070 XT, Radeon AI PRO R9700 or RX 6800 / 6900 series. It needs **12 GB of VRAM or more**. |
| **RAM** | 32 GB or more. Your RAM decides [which size](#which-model-should-i-pick) fits. 64 GB runs every size. |
| **Disk** | About 80 GB free. Use an SSD if you can: the first start is much faster. |
| **System** | Windows 10 / 11 or Linux, and a current graphics driver from NVIDIA or AMD. |

The installer sets up everything else. Two or three cards can share the model ([multi-GPU](../MULTI_GPU.md)).

Experimental, written and tested by community members on their own machines:

- **Older graphics cards** (Tesla P40 / V100, GTX 10, Radeon VII / MI50, RX 6700 XT, RX 5500 XT): [Older GPUs](../OLDER_GPUS.md).
- **Intel Arc**, built from source on Linux: [Intel Arc](../INTEL_ARC.md).
- **Apple Silicon Macs (M1 to M5)**, Qwen3.8-Flash-Next only, built from source by `./setup.sh` (the Metal engine): [Mac](../MAC.md).
- **AMD Ryzen AI Max (Strix Halo)**, built from source on Linux: [Strix Halo](../STRIX_HALO.md).
- **Older processors without AVX2**: they work, but slowly. [Older CPUs](../INSTALL.md#older-cpus-experimental).

The full list: [docs/INSTALL.md](../INSTALL.md#what-you-need).

## Which model should I pick?

The installer recommends one for your RAM. The same model comes in several sizes, compressed more or less. Smaller
sizes are faster. Larger sizes are a bit smarter.

| Your RAM | Take | Why |
| --- | --- | --- |
| **32 GB** | **Coder** | it fits 32 GB, and it is made for code (with a 24 GB card, Q2_0 and IQ2_XS run too) |
| **48 GB** | **IQ2_XS** (or Q2_0, the fastest) | the larger sizes do not fit |
| **64 GB** | **IQ2_XS** (recommended), or IQ3_XXS / IQ3_S | every size fits; IQ3_S is the best and the slowest |
| **96 GB or more** | **IQ3_S**, or Unsloth's UD-IQ4_XS (~4-bit) | room for the largest sizes with everything else open |

- **[Coder](../MODELS.md#coder):** a coding version with half of the experts removed. It reaches 91% of the full
  model's SWE-bench Verified score (measured by its authors) and fits 32 GB of RAM. It is weaker outside code,
  including Chinese and other CJK text (#438). For those, take Q2_0, IQ2_XS or IQ3_S, which keep every expert.
- **[Swift 1.5](../MODELS.md#swift-15):** a fine-tune that thinks for a much shorter time before it answers. You
  get the answer sooner, at about the same quality.
- **[Unsloth UD-IQ4_XS](../MODELS.md#unsloth-ud-iq4_xs):** Unsloth's ~4-bit version, between IQ3_S and
  UD-Q4_K_XL in quality. A 94 GB download. With less than ~80 GB of RAM, PolyStrata reads part of it from the SSD
  while it answers, so it is slower there (an NVMe SSD helps).
- **[Unsloth UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL and Q8_0](../MODELS.md#unsloths-files-ud-iq4_xs-to-q8_0):**
  4- to 8-bit, closer to the full model (93-95% the same next token as Q8_0). Fast where every expert fits in RAM
  (~88 GB for UD-Q4_K_XL up to ~136 GB for Q8_0); with less RAM PolyStrata reads part of them from the SSD while it
  answers, which is much slower (7-8.5 tokens/s for UD-Q4_K_XL on a 64 GB PC).
- **[OrcaRouter's Uncensored IQ3_XXS](../MODELS.md#orcarouter-uncensored-iq3_xxs):** you set it up by hand. It is
  not in the installer's menu.

Sizes, downloads and what fits where: [docs/MODELS.md](../MODELS.md). To add another model later, run
`SETUP.bat` (Linux: `./setup.sh --setup`).

## How does it work?

The diagram and how it works: [HOW_IT_WORKS_MODELS.md](../HOW_IT_WORKS_MODELS.md#qwen38-flash-next).
