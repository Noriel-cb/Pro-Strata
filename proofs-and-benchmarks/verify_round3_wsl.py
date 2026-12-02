#!/usr/bin/env python3
"""proofs-and-benchmarks/verify_round3_wsl.py
Verifiable Round 3 benchmark & lossless parity harness for WSL (Linux CUDA) on native WSL disk models.
Records provenance, binary SHA-256 hashes, prompt SHA-256 hashes, exact CLI commands,
peak VRAM (nvidia-smi), deterministic greedy (--cache-bias 0) parity, and 20/16/12/8 GB VRAM matrix.
"""
import hashlib, json, os, statistics, subprocess, sys, threading, time, urllib.request
from datetime import datetime, timezone

HOME     = os.path.expanduser("~")
R3_BIN   = os.environ.get("R3_BIN", os.path.join(HOME, "build-prefill-1k", "bin"))
BASE_BIN = os.environ.get("BASE_BIN", os.path.join(HOME, "bin-v4fix"))
OUT_JSON = os.environ.get("OUT_JSON", "proofs-and-benchmarks/raw/round3_wsl_vram_matrix.json")
PORT     = 8196
TRIALS   = 2
TIERS    = [20, 16, 12, 8]

PARA = (
    "Modern sparse Mixture-of-Experts language models partition feed-forward capacity across hundreds of "
    "specialized sub-networks while activating only a small top-k subset per token. On memory-constrained GPUs "
    "and shared-memory APUs, inference throughput depends on keeping hot experts resident in device memory, "
    "overlapping PCIe or unified-memory staging with compute, compacting key-value caches with quantization, "
    "and minimizing per-layer kernel launch overhead via CUDA or HIP graphs. "
)
def make_prompt(sections: int) -> str:
    lines = [f"[Section {i+1:03d}] {PARA}CheckValue={(i*37+13)%997}." for i in range(sections)]
    lines.append("Summarize the three most important systems engineering tradeoffs described above in concise bullet points.")
    return "\n".join(lines)

PROMPT_1K = make_prompt(16)
PROMPT_2K = make_prompt(28)
PROMPT_PARITY = make_prompt(4)

VRAM_RESERVE = {
    20: {"poly": None,    "qfn": "1024"},
    16: {"poly": "5376",  "qfn": "5376"},
    12: {"poly": "9472",  "qfn": "9472"},
    8:  {"poly": "13568", "qfn": "13568"},
}

SPECS = [
    {
        "id": "qwen36", "kind": "poly", "label": "Qwen3.6-35B-A3B (IQ3_XXS, WSL disk)",
        "model": os.path.join(HOME, "models-q36", "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"),
        "base_args": ["--max-context", "16384", "--kv", "q8_0", "--cache-bias", "1"],
        "parity_args": ["--max-context", "8192", "--kv", "q8_0", "--cache-bias", "0"],
        "prompts": [PROMPT_1K], "gen": 128,
    },
    {
        "id": "qfn80b", "kind": "qfn", "label": "Qwen3.8-Flash-Next-80B (IQ3_XXS + MTP, WSL disk)",
        "model": os.path.join(HOME, "models", "Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf"),
        "base_args": ["--max-context", "16384", "--kv", "q8_0", "--cache-bias", "1", "--draft-model", os.path.join(HOME, "models", "mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf")],
        "base_args8": ["--max-context", "8192", "--kv", "q4_0", "--cache-bias", "1"],
        "parity_args": ["--max-context", "8192", "--kv", "q8_0", "--cache-bias", "0"],
        "prompts": [PROMPT_1K, PROMPT_2K], "gen": 96,
    },
]

def sha256_file(p):
    if not os.path.exists(p): return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()

def sha256_str(s): return hashlib.sha256(s.encode("utf-8")).hexdigest()

def sh(cmd):
    try: return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return ""

def sample_vram_mib():
    s = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
    try: return int(s.splitlines()[0].strip())
    except Exception: return None

def run_session(bin_dir, spec, tier_gb, extra_args, prompts, gen_tokens, env_extra=None):
    front = os.path.join(bin_dir, "unbiased-strata")
    eng   = os.path.join(bin_dir, "strata-poly")
    reserve = VRAM_RESERVE[tier_gb][spec["kind"]]
    eng_args = ["--model", spec["model"], "--threads", "10", *extra_args]
    if reserve is not None:
        eng_args += ["--vram-reserve-mib", reserve]
    cli = [front, "--engine", eng, "-m", spec["model"], "--host", "127.0.0.1", "--port", str(PORT),
           "--threads", "10", "--offline", "--", *eng_args]
    exact_cli = " ".join(cli)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:" + env.get("LD_LIBRARY_PATH", "")
    if env_extra: env.update(env_extra)

    proc = subprocess.Popen(cli, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    stderr_lines = []
    def drain():
        for line in proc.stderr:
            stderr_lines.append(line.rstrip("\n"))
            if len(stderr_lines) > 400: stderr_lines.pop(0)
    t_err = threading.Thread(target=drain, daemon=True)
    t_err.start()

    peak_vram = [0]
    stop_poll = threading.Event()
    def poller():
        while not stop_poll.is_set():
            v = sample_vram_mib()
            if v is not None and v > peak_vram[0]: peak_vram[0] = v
            stop_poll.wait(0.4)
    t_poll = threading.Thread(target=poller, daemon=True)
    t_poll.start()

    try:
        ready = False
        for _ in range(240):
            if proc.poll() is not None:
                time.sleep(0.2)
                raise RuntimeError(f"exited {proc.returncode}: " + "\n".join(stderr_lines[-15:]))
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1.5) as r:
                    if r.status == 200: ready = True; break
            except Exception: pass
            time.sleep(0.5)
        if not ready: raise RuntimeError("health timeout")

        turns = []
        for p in prompts:
            payload = json.dumps({
                "model": "x", "stream": False, "max_tokens": gen_tokens, "temperature": 0, "seed": 1,
                "messages": [{"role": "user", "content": p}],
            }).encode("utf-8")
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                         data=payload, headers={"content-type": "application/json"})
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.loads(r.read().decode("utf-8"))
            wall = time.monotonic() - t0
            tm = j.get("timings") or {}
            msg = (j.get("choices") or [{}])[0].get("message") or {}
            full_text = (msg.get("reasoning_content") or "") + "\n---\n" + (msg.get("content") or "")
            turns.append({
                "prompt_n": tm.get("prompt_n", 0),
                "prompt_ms": round(tm.get("prompt_ms", 0.0), 1),
                "prompt_tps": round(tm.get("prompt_per_second", 0.0), 1),
                "pred_n": tm.get("predicted_n", 0),
                "pred_ms": round(tm.get("predicted_ms", 0.0), 1),
                "pred_tps": round(tm.get("predicted_per_second", 0.0), 2),
                "draft_accepted": tm.get("draft_n_accepted", 0),
                "draft_total": tm.get("draft_n", 0),
                "wall_s": round(wall, 2),
                "text": full_text,
                "text_sha256": sha256_str(full_text),
            })
        telem = [l for l in stderr_lines if any(k in l.lower() for k in ("expert", "cache", "vram", "slots", "resident", "sm_86", "packing"))][:12]
        return {"ok": True, "exact_cli": exact_cli, "peak_vram_mib": peak_vram[0], "telemetry": telem, "turns": turns}
    except Exception as e:
        return {"ok": False, "exact_cli": exact_cli, "peak_vram_mib": peak_vram[0], "error": str(e), "stderr_tail": "\n".join(stderr_lines[-15:])}
    finally:
        stop_poll.set()
        proc.kill()
        try: proc.wait(timeout=5)
        except Exception: pass
        time.sleep(1.0)

def main():
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    prov = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "platform": "wsl",
        "os": sh("uname -sr"),
        "gpu": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"),
        "nvcc": sh("nvcc --version | tail -n 1"),
        "r3_bin_dir": R3_BIN,
        "base_bin_dir": BASE_BIN if os.path.exists(os.path.join(BASE_BIN, "strata-poly")) else None,
        "binaries_sha256": {
            "r3_unbiased_strata": sha256_file(os.path.join(R3_BIN, "unbiased-strata")),
            "r3_strata_poly": sha256_file(os.path.join(R3_BIN, "strata-poly")),
            "r3_strata": sha256_file(os.path.join(R3_BIN, "strata")),
            "base_unbiased_strata": sha256_file(os.path.join(BASE_BIN, "unbiased-strata")),
            "base_strata_poly": sha256_file(os.path.join(BASE_BIN, "strata-poly")),
            "base_strata": sha256_file(os.path.join(BASE_BIN, "strata")),
        },
        "prompts_sha256": {
            "prompt_1k": sha256_str(PROMPT_1K),
            "prompt_2k": sha256_str(PROMPT_2K),
            "prompt_parity": sha256_str(PROMPT_PARITY),
        },
        "tiers_gb": TIERS,
        "trials": TRIALS,
    }
    res = {"provenance": prov, "greedy_parity": [], "benchmarks": []}
    print("=== WSL PROVENANCE ===", flush=True)
    print(json.dumps(prov, indent=2), flush=True)

    print("\n=== 1. WSL DETERMINISTIC GREEDY PARITY (--cache-bias 0, temp=0, seed=1) ===", flush=True)
    for spec in SPECS:
        for tier in [20, 12]:
            ref = run_session(BASE_BIN, spec, tier, spec["parity_args"], [PROMPT_PARITY], 64)
            r3  = run_session(R3_BIN,   spec, tier, spec["parity_args"], [PROMPT_PARITY], 64)
            exact, mc, tc, fd = False, 0, 0, -1
            if ref["ok"] and r3["ok"]:
                a, b = ref["turns"][0]["text"], r3["turns"][0]["text"]
                tc = max(len(a), len(b))
                i = 0
                while i < min(len(a), len(b)) and a[i] == b[i]: i += 1
                mc = i; exact = (a == b); fd = -1 if exact else i
            rec = {
                "model": spec["id"], "tier_gb": tier, "exact": exact, "match_chars": mc, "total_chars": tc, "first_diff": fd,
                "ref_sha256": ref["turns"][0]["text_sha256"] if ref["ok"] else None,
                "r3_sha256":  r3["turns"][0]["text_sha256"]  if r3["ok"]  else None,
                "ref_ok": ref["ok"], "r3_ok": r3["ok"],
                "error": None if (ref["ok"] and r3["ok"]) else (ref.get("error") or r3.get("error")),
            }
            res["greedy_parity"].append(rec)
            print(f"PARITY {spec['id']} @ {tier}GB: exact={exact} ({mc}/{tc}) ref={str(rec['ref_sha256'])[:12]} r3={str(rec['r3_sha256'])[:12]}", flush=True)
            with open(OUT_JSON, "w") as f: json.dump(res, f, indent=2)

    print("\n=== 2. WSL VRAM MATRIX BENCHMARKS (20 / 16 / 12 / 8 GB) ===", flush=True)
    for spec in SPECS:
        for tier in TIERS:
            run_args = spec.get("base_args8", spec["base_args"]) if tier == 8 else spec["base_args"]
            entry = {"model": spec["id"], "label": spec["label"], "tier_gb": tier, "reserve_mib": VRAM_RESERVE[tier][spec["kind"]], "arms": {}}
            for arm_name, bdir in [("baseline_v4fix", BASE_BIN), ("round3", R3_BIN)]:
                trial_runs = []
                for _ in range(TRIALS):
                    r = run_session(bdir, spec, tier, run_args, spec["prompts"], spec["gen"])
                    if r["ok"]:
                        for t in r["turns"]: t.pop("text", None)
                    trial_runs.append(r)
                ok_runs = [r for r in trial_runs if r["ok"]]
                summary = {}
                if ok_runs:
                    summary["turns"] = []
                    for ti in range(len(ok_runs[0]["turns"])):
                        pf = [r["turns"][ti]["prompt_tps"] for r in ok_runs]
                        dc = [r["turns"][ti]["pred_tps"]   for r in ok_runs]
                        summary["turns"].append({
                            "prompt_n": ok_runs[0]["turns"][ti]["prompt_n"],
                            "pred_n": ok_runs[0]["turns"][ti]["pred_n"],
                            "prompt_tps_median": round(statistics.median(pf), 2), "prompt_tps_min": min(pf), "prompt_tps_max": max(pf),
                            "pred_tps_median":   round(statistics.median(dc), 2), "pred_tps_min":   min(dc), "pred_tps_max":   max(dc),
                        })
                    summary["peak_vram_mib_max"] = max(r["peak_vram_mib"] for r in ok_runs)
                    summary["telemetry"] = ok_runs[0]["telemetry"]
                    summary["exact_cli"] = ok_runs[0]["exact_cli"]
                entry["arms"][arm_name] = {"ok": len(ok_runs) == TRIALS, "summary": summary, "trials": trial_runs}
                t0 = summary.get("turns", [None])[0]
                t1 = summary.get("turns", [None, None])[1] if len(summary.get("turns", [])) > 1 else None
                msg = f"{spec['id']} {tier}GB [{arm_name}]: "
                msg += f"T1 pf={t0['prompt_tps_median']} dec={t0['pred_tps_median']}" if t0 else "FAILED"
                if t1: msg += f" | T2 pf={t1['prompt_tps_median']} dec={t1['pred_tps_median']}"
                msg += f" | peakVRAM={summary.get('peak_vram_mib_max', '?')} MiB"
                print(msg, flush=True)
            res["benchmarks"].append(entry)
            with open(OUT_JSON, "w") as f: json.dump(res, f, indent=2)

    print(f"\nSAVED WSL VERIFIABLE RESULTS: {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
