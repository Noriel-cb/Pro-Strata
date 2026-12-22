# Documents

These are upstream's documents (Strata, PolyStrata and UnbiasedStrata), kept as they were written, apart from short
notes marked "Pro-Strata". Pro-Strata's own documents and sections are `STEAM_DECK.md` (step-by-step Steam Deck
setup), `AMD_HIP.md` ("Steam Deck"), `models/qwen38.md` ("Pro-Strata on a small machine") and the licence paragraph
in `HOW_IT_WORKS.md`.

Where a document tells you to run `setup.py`, a Python tool, a shell script or the Python server, it means upstream
PolyStrata. None of those are in Pro-Strata (see the top-level `README.md`). The same goes for the engine messages and
code comments that name upstream's Python tools: they say how upstream makes those files. Links to files Pro-Strata
does not carry (bench results, the install, Mac and Intel Arc guides, the translations) are left as upstream wrote
them; those files are in upstream's repository.

`history/` holds UnbiasedStrata's README and plan as they were at commit `ff19037a`.

Added with PolyStrata poly.8 (merged 9 November 2026; see `UPSTREAM.md`), in English only (upstream's translations
are not kept):

- `FLINT.md`: RecursiveSI's Flint 40B-A2.5B (llama.cpp architecture `flint`).
- `ORNITH.md`: Ornith 1.5, 35B-A3B and 122B (architecture `qwen35moe`).
- `HOW_IT_WORKS_MODELS.md`: how each model family uses the card, with the three figures in `media/`.
- `models/`: one page a model (Clover, DeepSeek, Flint, Gemma 4, GLM, Kolibri 1, LFM2.5, MiniCPM-V, Ornith, Qwen3.6,
  Qwen3.8, Tiel Coder): what to download, how fast it ran on upstream's machines, and what it needs.
