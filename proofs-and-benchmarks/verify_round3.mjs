#!/usr/bin/env node
// proofs-and-benchmarks/verify_round3.mjs
// Reproducible, verifiable Round 3 benchmark & lossless parity harness for Pro-Strata.
// Records:
//   - Host OS, GPU, driver, git commit, binary SHA-256 hashes, prompt SHA-256 hash
//   - Exact CLI invocation + engine startup expert-cache / VRAM telemetry lines
//   - Peak VRAM sampled via nvidia-smi during each run (proving 20/16/12/8 GB caps)
//   - Deterministic greedy (--cache-bias 0, temp=0, seed=1) output SHA-256 + character parity
//   - Multi-trial runs (per-trial raw values + median/min/max) — zero cherry-picking.
import { spawn, execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const getArg = (k, def) => {
  const i = args.indexOf(k);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
};

const HOME     = homedir();
const PLATFORM = getArg("--platform", process.platform === "win32" ? "windows" : "wsl");
const R3_BIN   = getArg("--r3-bin", PLATFORM === "windows" ? join(REPO_ROOT, "build", "bin") : join(HOME, "build-r3-wsl", "bin"));
const BASE_BIN = getArg("--base-bin", PLATFORM === "windows" ? join(REPO_ROOT, "build-base", "bin") : join(HOME, "bin-baseline"));
const OUT_JSON = getArg("--out", PLATFORM === "windows"
  ? "proofs-and-benchmarks\\raw\\round3_pc_vram_matrix.json"
  : "proofs-and-benchmarks/raw/round3_wsl_vram_matrix.json");
const PORT     = Number(getArg("--port", PLATFORM === "windows" ? "8195" : "8196"));
const TRIALS   = Number(getArg("--trials", "2"));
const SKIP_BASE = args.includes("--skip-base");
const MODELS_FILTER = getArg("--models", "all").split(",");
const TIERS_FILTER  = getArg("--tiers", "20,16,12,8").split(",").map(Number);

const exe = (dir, name) => join(dir, PLATFORM === "windows" ? `${name}.exe` : name);

function sha256File(p) {
  if (!existsSync(p)) return null;
  return createHash("sha256").update(readFileSync(p)).digest("hex");
}
function sha256Str(s) {
  return createHash("sha256").update(s).digest("hex");
}
function sh(cmd) {
  try { return execSync(cmd, { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim(); }
  catch { return ""; }
}
function sampleVramMib() {
  const s = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits");
  const n = Number(s.split(/\r?\n/)[0]);
  return Number.isFinite(n) ? n : null;
}

const PARA = "Modern sparse Mixture-of-Experts language models partition feed-forward capacity across hundreds of specialized sub-networks while activating only a small top-k subset per token. On memory-constrained GPUs and shared-memory APUs, inference throughput depends on keeping hot experts resident in device memory, overlapping PCIe or unified-memory staging with compute, compacting key-value caches with quantization, and minimizing per-layer kernel launch overhead via CUDA or HIP graphs. ";
function makePrompt(sections) {
  const lines = [];
  for (let i = 0; i < sections; ++i) {
    lines.push(`[Section ${String(i + 1).padStart(3, "0")}] ${PARA}CheckValue=${(i * 37 + 13) % 997}.`);
  }
  lines.push("Summarize the three most important systems engineering tradeoffs described above in concise bullet points.");
  return lines.join("\n");
}

const PROMPT_1K = makePrompt(16); // ~1.3K tokens
const PROMPT_2K = makePrompt(28); // ~2.2K tokens
const PROMPT_PARITY = makePrompt(4); // ~350 tokens, fast deterministic greedy parity

const VRAM_RESERVE = {
  20: { poly: null,   qfn: "1024" },  // native 20 GB RTX 3080
  16: { poly: "5376", qfn: "5376" },  // 1280 + 4096 MiB
  12: { poly: "9472", qfn: "9472" },  // 1280 + 8192 MiB
  8:  { poly: "13568", qfn: "13568" }, // 1280 + 12288 MiB
};

function getSpecs() {
  if (PLATFORM === "windows") {
    const M = getArg("--models-dir", process.env.MODELS_DIR || join(HOME, "models"));
    return [
      {
        id: "qwen36", kind: "poly", label: "Qwen3.6-35B-A3B (IQ3_XXS)",
        model: `${M}\\Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf`,
        baseArgs: ["--max-context", "16384", "--kv", "q8_0", "--cache-bias", "1"],
        parityArgs: ["--max-context", "8192", "--kv", "q8_0", "--cache-bias", "0"],
        prompts: [PROMPT_1K], gen: 128,
      },
      {
        id: "gemma4", kind: "poly", label: "Gemma-4-26B-A4B (Q4_K_XL + MTP)",
        model: `${M}\\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`,
        baseArgs: ["--max-context", "16384", "--kv", "int8", "--cache-bias", "1", "--draft-model", `${M}\\mtp-gemma-4-26B-A4B-it-Q4_0.gguf`],
        parityArgs: ["--max-context", "8192", "--kv", "int8", "--cache-bias", "0"],
        prompts: [PROMPT_1K], gen: 128,
      },
      {
        id: "inkling_gsq", kind: "poly", label: "Inkling-2-Mini (GSQ-RCO-IQ3_S + DSpark)",
        model: `${M}\\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf`,
        baseArgs: ["--max-context", "16384", "--kv", "fp16", "--cache-bias", "1", "--draft-model", `${M}\\dspark-GSQ-Inkling-2-Mini-Q8_0.gguf`],
        parityArgs: ["--max-context", "8192", "--kv", "fp16", "--cache-bias", "0"],
        prompts: [PROMPT_1K], gen: 128,
      },
      {
        id: "qfn80b", kind: "qfn", label: "Qwen3.8-Flash-Next-80B (IQ3_XXS + MTP)",
        model: `${M}\\Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf`,
        baseArgs: ["--max-context", "16384", "--kv", "q8_0", "--cache-bias", "1", "--draft-model", `${M}\\mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf`],
        baseArgs8: ["--max-context", "8192", "--kv", "q4_0", "--cache-bias", "1"],
        parityArgs: ["--max-context", "8192", "--kv", "q8_0", "--cache-bias", "0"],
        prompts: [PROMPT_1K, PROMPT_2K], gen: 96,
      },
    ];
  }
  // WSL native Linux disk models (override via --models-dir or $HOME/models*)
  const M_Q36 = getArg("--models-q36", join(HOME, "models-q36"));
  const M_QFN = getArg("--models-qfn", join(HOME, "models"));
  return [
    {
      id: "qwen36", kind: "poly", label: "Qwen3.6-35B-A3B (IQ3_XXS, WSL disk)",
      model: join(M_Q36, "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"),
      baseArgs: ["--max-context", "16384", "--kv", "q8_0", "--cache-bias", "1"],
      parityArgs: ["--max-context", "8192", "--kv", "q8_0", "--cache-bias", "0"],
      prompts: [PROMPT_1K], gen: 128,
    },
    {
      id: "qfn80b", kind: "qfn", label: "Qwen3.8-Flash-Next-80B (IQ3_XXS + MTP, WSL disk)",
      model: join(M_QFN, "Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf"),
      baseArgs: ["--max-context", "16384", "--kv", "q8_0", "--cache-bias", "1", "--draft-model", join(M_QFN, "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf")],
      baseArgs8: ["--max-context", "8192", "--kv", "q4_0", "--cache-bias", "1"],
      parityArgs: ["--max-context", "8192", "--kv", "q8_0", "--cache-bias", "0"],
      prompts: [PROMPT_1K, PROMPT_2K], gen: 96,
    },
  ];
}

function median(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : +(0.5 * (s[m - 1] + s[m])).toFixed(3);
}

async function runServerSession(binDir, spec, tierGb, extraArgs, prompts, genTokens, envExtra = {}) {
  const front = exe(binDir, "unbiased-strata");
  const eng   = exe(binDir, "strata-poly");
  const reserve = VRAM_RESERVE[tierGb][spec.kind];
  const engineArgs = ["--model", spec.model, "--threads", "10", ...extraArgs];
  if (reserve !== null) engineArgs.push("--vram-reserve-mib", reserve);

  const cliArgs = [
    "--engine", eng, "-m", spec.model,
    "--host", "127.0.0.1", "--port", String(PORT),
    "--threads", "10", "--offline", "--",
    ...engineArgs,
  ];
  const exactCli = `${front} ${cliArgs.map(a => a.includes(" ") ? `"${a}"` : a).join(" ")}`;

  const proc = spawn(front, cliArgs, {
    env: { ...process.env, ...envExtra },
    stdio: ["ignore", "pipe", "pipe"],
  });
  let stderr = "";
  proc.stderr.on("data", d => { stderr += d.toString(); if (stderr.length > 32000) stderr = stderr.slice(-32000); });
  let peakVramMib = 0;
  const poll = setInterval(() => {
    const v = sampleVramMib();
    if (v !== null && v > peakVramMib) peakVramMib = v;
  }, 400);

  try {
    let ready = false;
    for (let i = 0; i < 240; ++i) {
      if (proc.exitCode !== null) throw new Error(`server exited ${proc.exitCode}: ${stderr.slice(-1000)}`);
      try {
        const r = await fetch(`http://127.0.0.1:${PORT}/health`);
        if (r.status === 200) { ready = true; break; }
      } catch {}
      await new Promise(r => setTimeout(r, 500));
    }
    if (!ready) throw new Error("server health timeout");
    const vLoad = sampleVramMib();
    if (vLoad !== null && vLoad > peakVramMib) peakVramMib = vLoad;

    const turns = [];
    for (const p of prompts) {
      const body = {
        model: "x", stream: false, max_tokens: genTokens, temperature: 0, seed: 1,
        messages: [{ role: "user", content: p }],
      };
      const t0 = performance.now();
      const res = await fetch(`http://127.0.0.1:${PORT}/v1/chat/completions`, {
        method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
      const j = await res.json();
      const wall = (performance.now() - t0) / 1000;
      const t = j.timings || {};
      const msg = j.choices?.[0]?.message || {};
      const fullText = (msg.reasoning_content || "") + "\n---\n" + (msg.content || "");
      turns.push({
        prompt_n: t.prompt_n ?? 0,
        prompt_ms: +(t.prompt_ms ?? 0).toFixed(1),
        prompt_tps: +(t.prompt_per_second ?? 0).toFixed(1),
        pred_n: t.predicted_n ?? 0,
        pred_ms: +(t.predicted_ms ?? 0).toFixed(1),
        pred_tps: +(t.predicted_per_second ?? 0).toFixed(2),
        draft_accepted: t.draft_n_accepted ?? 0,
        draft_total: t.draft_n ?? 0,
        wall_s: +wall.toFixed(2),
        text: fullText,
        text_sha256: sha256Str(fullText),
      });
    }

    const telemetry = stderr.split(/\r?\n/)
      .filter(l => /expert|cache|vram|slots|resident|sm_86|routed|packing|layers/i.test(l))
      .slice(0, 12);

    return { ok: true, exact_cli: exactCli, peak_vram_mib: peakVramMib, telemetry, turns };
  } catch (err) {
    return { ok: false, exact_cli: exactCli, peak_vram_mib: peakVramMib, error: String(err), stderr_tail: stderr.slice(-800) };
  } finally {
    clearInterval(poll);
    proc.kill("SIGKILL");
    await new Promise(r => setTimeout(r, 1200));
  }
}

async function main() {
  const specs = getSpecs().filter(s => MODELS_FILTER.includes("all") || MODELS_FILTER.includes(s.id));
  const provenance = {
    generated_at: new Date().toISOString(),
    platform: PLATFORM,
    os: `${process.platform} ${process.arch}`,
    gpu: sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
    git_head: sh(`git -C "${REPO_ROOT}" rev-parse --short HEAD`),
    r3_bin_dir: R3_BIN,
    base_bin_dir: SKIP_BASE ? null : BASE_BIN,
    binaries_sha256: {
      r3_unbiased_strata: sha256File(exe(R3_BIN, "unbiased-strata")),
      r3_strata_poly:     sha256File(exe(R3_BIN, "strata-poly")),
      r3_strata:          sha256File(exe(R3_BIN, "strata")),
      base_unbiased_strata: SKIP_BASE ? null : sha256File(exe(BASE_BIN, "unbiased-strata")),
      base_strata_poly:     SKIP_BASE ? null : sha256File(exe(BASE_BIN, "strata-poly")),
      base_strata:          SKIP_BASE ? null : sha256File(exe(BASE_BIN, "strata")),
    },
    prompts_sha256: {
      prompt_1k: sha256Str(PROMPT_1K),
      prompt_2k: sha256Str(PROMPT_2K),
      prompt_parity: sha256Str(PROMPT_PARITY),
    },
    tiers_gb: TIERS_FILTER,
    trials: TRIALS,
  };

  const results = { provenance, greedy_parity: [], benchmarks: [] };
  mkdirSync(dirname(OUT_JSON), { recursive: true });

  console.log("=== PROVENANCE ===");
  console.log(JSON.stringify(provenance, null, 2));

  // 1. Greedy lossless parity gate (--cache-bias 0, temp=0, seed=1) at 20 GB & 12 GB
  console.log("\n=== 1. DETERMINISTIC GREEDY PARITY (--cache-bias 0, temp=0, seed=1) ===");
  for (const spec of specs) {
    if (!existsSync(spec.model)) { console.log(`SKIP missing model: ${spec.model}`); continue; }
    for (const tier of [20, 12].filter(t => TIERS_FILTER.includes(t))) {
      // Compare Round 3 default vs Round 3 with R3 switches OFF (or base binary when available)
      const refBin = (!SKIP_BASE && existsSync(exe(BASE_BIN, "strata-poly"))) ? BASE_BIN : R3_BIN;
      const refEnv = refBin === R3_BIN ? { STRATA_SLOTS_WARP: "0", STRATA_PLE_BATCH: "0", STRATA_RAM_ADAPT: "0" } : {};
      const ref = await runServerSession(refBin, spec, tier, spec.parityArgs, [PROMPT_PARITY], 64, refEnv);
      const r3  = await runServerSession(R3_BIN, spec, tier, spec.parityArgs, [PROMPT_PARITY], 64, {});
      let exact = false, matchChars = 0, totalChars = 0, firstDiff = -1;
      if (ref.ok && r3.ok) {
        const a = ref.turns[0].text, b = r3.turns[0].text;
        totalChars = Math.max(a.length, b.length);
        const mn = Math.min(a.length, b.length);
        let i = 0;
        for (; i < mn && a[i] === b[i]; ++i) {}
        matchChars = i;
        exact = (a === b);
        firstDiff = exact ? -1 : i;
      }
      const rec = {
        model: spec.id, tier_gb: tier, ref_bin: refBin,
        exact, match_chars: matchChars, total_chars: totalChars, first_diff: firstDiff,
        ref_sha256: ref.ok ? ref.turns[0].text_sha256 : null,
        r3_sha256:  r3.ok  ? r3.turns[0].text_sha256  : null,
        ref_ok: ref.ok, r3_ok: r3.ok,
        error: !ref.ok ? ref.error : (!r3.ok ? r3.error : null),
      };
      results.greedy_parity.push(rec);
      console.log(`PARITY ${spec.id} @ ${tier}GB: exact=${exact} (${matchChars}/${totalChars}) ref=${rec.ref_sha256?.slice(0,12)} r3=${rec.r3_sha256?.slice(0,12)}`);
      writeFileSync(OUT_JSON, JSON.stringify(results, null, 2));
    }
  }

  // 2. Full 20 / 16 / 12 / 8 GB VRAM Benchmark Matrix (Baseline vs Round 3, multi-trial)
  console.log("\n=== 2. VRAM MATRIX BENCHMARKS (20 / 16 / 12 / 8 GB) ===");
  for (const spec of specs) {
    if (!existsSync(spec.model)) continue;
    for (const tier of TIERS_FILTER) {
      const arms = SKIP_BASE || !existsSync(exe(BASE_BIN, "strata-poly"))
        ? [["round3", R3_BIN]]
        : [["baseline", BASE_BIN], ["round3", R3_BIN]];
      const entry = { model: spec.id, label: spec.label, tier_gb: tier, reserve_mib: VRAM_RESERVE[tier][spec.kind], arms: {} };

      for (const [armName, binDir] of arms) {
        const trialRuns = [];
        const runArgs = (tier === 8 && spec.baseArgs8) ? spec.baseArgs8 : spec.baseArgs;
        for (let tr = 0; tr < TRIALS; ++tr) {
          const r = await runServerSession(binDir, spec, tier, runArgs, spec.prompts, spec.gen, {});
          if (r.ok) {
            // Strip full text from benchmark JSON to keep it compact; keep text_sha256 for verifiability!
            for (const t of r.turns) delete t.text;
          }
          trialRuns.push(r);
        }
        const okRuns = trialRuns.filter(r => r.ok);
        const summary = {};
        if (okRuns.length > 0) {
          const nTurns = okRuns[0].turns.length;
          summary.turns = [];
          for (let ti = 0; ti < nTurns; ++ti) {
            const pf = okRuns.map(r => r.turns[ti].prompt_tps);
            const dc = okRuns.map(r => r.turns[ti].pred_tps);
            summary.turns.push({
              prompt_n: okRuns[0].turns[ti].prompt_n,
              pred_n: okRuns[0].turns[ti].pred_n,
              prompt_tps_median: median(pf), prompt_tps_min: Math.min(...pf), prompt_tps_max: Math.max(...pf),
              pred_tps_median:   median(dc), pred_tps_min:   Math.min(...dc), pred_tps_max:   Math.max(...dc),
            });
          }
          summary.peak_vram_mib_max = Math.max(...okRuns.map(r => r.peak_vram_mib || 0));
          summary.telemetry = okRuns[0].telemetry;
          summary.exact_cli = okRuns[0].exact_cli;
        }
        entry.arms[armName] = { ok: okRuns.length === TRIALS, summary, trials: trialRuns };
        const t0 = summary.turns?.[0];
        const t1 = summary.turns?.[1];
        console.log(
          `${spec.id} ${tier}GB [${armName}]: ` +
          (t0 ? `T1 pf=${t0.prompt_tps_median} dec=${t0.pred_tps_median}` : `FAILED`) +
          (t1 ? ` | T2 pf=${t1.prompt_tps_median} dec=${t1.pred_tps_median}` : ``) +
          ` | peakVRAM=${summary.peak_vram_mib_max ?? "?"} MiB`
        );
      }
      results.benchmarks.push(entry);
      writeFileSync(OUT_JSON, JSON.stringify(results, null, 2));
    }
  }

  console.log(`\nSAVED VERIFIABLE RESULTS: ${OUT_JSON}`);
}

main().catch(e => { console.error(e); process.exit(1); });
