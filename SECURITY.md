# Security Policy & Responsible Use

## Supported Versions

Security fixes are provided on a best-effort basis for the latest commit on `main` and the most recent release builds of
Pro-Strata (`unbiased-strata`, `strata-poly`, `strata`, `strata-pack`, `strata-mtp`, and `strata-dsv41`). Older
branches and experimental build snapshots are not maintained.

---

## Reporting a Vulnerability (48-Hour Minimum Private Notice)

**Please do not report security vulnerabilities through public GitHub issues, pull requests, or discussions.**

If you discover a security vulnerability in Pro-Strata:

1. **Report privately first** using GitHub's private vulnerability reporting form:
   - [Report a vulnerability on GitHub](https://github.com/Noriel-cb/Pro-Strata/security/advisories/new)
2. **Allow at least 48 hours of private notice before any public disclosure** (including public issues, blog posts,
   social media threads, advisories, or proof-of-concept exploits). This minimum 48-hour window gives maintainers time to
   reproduce the issue, assess impact, and prepare a fix or mitigation for users. For complex memory-safety, parser, or
   GPU-kernel issues, we appreciate additional coordinated disclosure time when feasible.

### What to Include in Your Report

To help us triage and fix the issue quickly, please include:

- Affected binary (`unbiased-strata`, `strata-poly`, `strata`, `strata-pack`, `strata-mtp`, etc.) and commit hash or release tag
- Operating system, GPU/APU model, and CUDA/ROCm driver version
- Exact command-line flags and minimal reproduction steps (or sanitized proof-of-concept input)
- Expected vs. actual behavior and an assessment of potential security impact
- Any suggested fix or mitigation (optional)

We will acknowledge receipt as promptly as possible and coordinate credit/acknowledgement if you wish to be named once a
fix is published.

---

## Security Scope

### In Scope

- **HTTP server & API layer (`unbiased-strata`):** Authentication/API-key bypasses, malformed HTTP/JSON/SSE/image payload
  crashes, request smuggling, path traversal, or memory corruption reachable over the OpenAI-compatible API.
- **File & tensor parsers:** Memory corruption, out-of-bounds access, integer overflows, or arbitrary code execution when
  loading crafted `.gguf` models, `--draft-model`, `--mmproj` vision projectors, `--expert-profile` files, or packed
  model artifacts.
- **Frontend ↔ Engine IPC & subprocess handling:** Argument injection, command injection, unintended file writes, or
  privilege-boundary issues between `unbiased-strata` and child binaries.
- **Session isolation & memory safety:** Cross-session KV-cache or conversation-state leakage (including parked
  conversations under `--conversation-cache-mib` and multi-sequence `--batch` serving), use-after-free, or buffer
  overflows in C++/CUDA/HIP host and device code.
- **Remote/API resource exhaustion:** Unhandled memory exhaustion or GPU/APU lockup vectors triggerable through API input
  (beyond normal configured context/batch limits).

### Out of Scope

- Model-level behavior, refusals, bias, or hallucinations originating from third-party model weights loaded by the user
- Bugs strictly inside third-party GPU drivers, OS kernels, CUDA, or ROCm/HIP runtimes (please report those to NVIDIA,
  AMD, or your OS vendor)
- Attacks requiring existing local shell/admin access to the host machine

### Upstream Coordination

Pro-Strata builds on [llama.cpp](https://github.com/ggml-org/llama.cpp),
[UnbiasedStrata](https://github.com/robertkarl/UnbiasedStrata),
[PolyStrata](https://github.com/simplexai-labs/PolyStrata), and [Strata](https://github.com/Niko1221/Strata). When a
reported issue originates in an upstream component, we will coordinate disclosure responsibly with the relevant upstream
maintainers whenever applicable.

---

## Operational Security & Deployment Notices

1. **Bind locally by default:** `unbiased-strata` is designed for local-first inference (`--host 127.0.0.1`). Do **not**
   bind to `0.0.0.0` or expose the server directly to untrusted networks. If you serve over a private LAN, always set
   `--api-key` (or `LLAMA_API_KEY`) and place the server behind an authenticated TLS reverse proxy.
2. **Verify model and binary provenance:** Loading untrusted GGUF files, vision projectors (`--mmproj`), draft models,
   or prebuilt binaries carries inherent risk in native C++/GPU runtimes. Download weights only from trusted sources and
   verify file hashes.
3. **Offline & zero-telemetry operation:** Pro-Strata contains no telemetry, analytics, or hidden outbound network calls
   (and supports `--offline`). Any unexpected outbound traffic from a Pro-Strata binary should be treated as a bug or
   tampering and reported immediately.
4. **Accuracy, quantization, and `--cache-bias` notice:** Quantized weights (`IQ3_XXS`, `IQ3_S`, `Q4_K_XL`, 8-bit/4-bit
   KV caches) and `--cache-bias > 0` trade exact fidelity for memory footprint and speed. Do **not** rely on unverified
   outputs for medical, legal, financial, structural, or safety-critical decisions.
5. **Hardware, thermal, and memory-limit safety:** Sustained GPU, system RAM, and NVMe streaming workloads generate
   significant heat and memory pressure. Keep stock hardware thermal protections enabled; on shared-memory APUs such as
   the Steam Deck, keep OS memory/GTT safeguards active (`systemd` memory caps / watchdog) to avoid system freezes.
6. **No warranty:** Pro-Strata is provided under the [MIT License](LICENSE) **"AS IS"**, without warranty of any kind.
   Operators are solely responsible for securing their host environment, network boundaries, and loaded third-party model
   weights.

---

## A Plea for Responsible and Safe Use

Pro-Strata was built to make capable local AI accessible on everyday gaming PCs, laptops, and handhelds — giving users
privacy, offline ownership, and creative freedom without needing datacenter hardware.

**Please use this software responsibly, ethically, and safely.**

- **Do no harm:** Do not use Pro-Strata to create, assist with, or accelerate malware, cyberattacks, fraud, harassment,
  impersonation, non-consensual or exploitative content, child sexual abuse material (CSAM), violence, self-harm, or
  chemical, biological, radiological, or nuclear (CBRN) harm.
- **Respect laws and model licenses:** Pro-Strata does not ship model weights. Each model you load carries its own
  license and acceptable-use terms — please honor them along with applicable local and international laws.
- **Be transparent and verify outputs:** Clearly disclose AI-generated content where deception could cause harm, and
  independently verify factual, technical, legal, medical, or financial outputs before acting on them.
- **Protect user privacy:** If you wrap Pro-Strata in a shared service or multi-user tool, protect user prompts and
  conversation histories in transit and at rest, and never log sensitive personal data without explicit consent.

Open, local-first AI thrives when the community proves it can be used constructively, thoughtfully, and safely. Thank
you for helping keep this ecosystem trustworthy.
