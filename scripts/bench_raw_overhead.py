#!/usr/bin/env python3
"""
Category 1 Benchmark: Raw Inference & Application Overhead.
Compares direct pinned `llama.cpp` (`llama-bench`) against `rt` (`lite`), `rt` (`standalone`),
and experimental `native-cuda` (Qwen4-35B-A3B only), strictly sequentially on an idle GPU.

Records >= 5 measured repetitions per prompt length after a separate warmup pass:
  - Cold model load time, warmup (excluded from steady-state)
  - Prefill tok/s, Decode tok/s, TTFT (ms), ITL p50/p95/p99 (ms), IPC overhead (ms)
  - Peak VRAM and process RSS
  - Median overhead (%) of `rt` vs direct `llama-bench`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Dict, List


HOME_DIR = Path.home()
LLAMA_LIB_DIR = Path(os.environ.get("LLAMA_BUILD_BIN", str(HOME_DIR / "build/llama.cpp-cuda/bin")))
LLAMA_BENCH = LLAMA_LIB_DIR / "llama-bench"
LITE_RT = Path(os.environ.get("RT_LITE_BIN", str(HOME_DIR / "dist-v0.1.0/rt-lite/rt")))
STD_RT = Path(os.environ.get("RT_STANDALONE_BIN", str(HOME_DIR / "dist-v0.1.0/rt-standalone/rt")))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1024 * 1024):
            h.update(c)
    return h.hexdigest()


def median_iqr(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"median": 0.0, "min": 0.0, "max": 0.0, "iqr": 0.0}
    s = sorted(vals)
    med = statistics.median(s)
    q1 = s[len(s) // 4]
    q3 = s[(3 * len(s)) // 4]
    return {
        "median": round(med, 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
        "iqr": round(q3 - q1, 3),
    }


def run_llama_bench(model_path: str, prompt_lens: List[int], gen_tokens: int, reps: int) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_LIB_DIR}:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    p_str = ",".join(str(x) for x in prompt_lens)
    # Run pp (prefill) and tg (decode) at matched prompt lengths & gen_tokens
    cmd = [
        str(LLAMA_BENCH),
        "-m", model_path,
        "-ngl", "999",
        "-fa", "1",
        "-b", "512",
        "-ub", "512",
        "-r", str(reps),
        "-p", p_str,
        "-n", str(gen_tokens),
        "-o", "json",
    ]
    t0 = time.monotonic()
    out = subprocess.check_output(cmd, env=env, text=True)
    wall_s = time.monotonic() - t0
    rows = json.loads(out)
    pp = {}
    tg = None
    for r in rows:
        samples = r.get("samples_ts", [])
        if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
            pp[int(r["n_prompt"])] = {
                "avg_ts": round(float(r["avg_ts"]), 2),
                "stddev_ts": round(float(r["stddev_ts"]), 2),
                "samples_ts": [round(float(x), 2) for x in samples],
                "median_ts": round(statistics.median(samples), 2) if samples else round(float(r["avg_ts"]), 2),
            }
        elif r.get("n_prompt", 0) == 0 and r.get("n_gen", 0) == gen_tokens:
            tg = {
                "avg_ts": round(float(r["avg_ts"]), 2),
                "stddev_ts": round(float(r["stddev_ts"]), 2),
                "samples_ts": [round(float(x), 2) for x in samples],
                "median_ts": round(statistics.median(samples), 2) if samples else round(float(r["avg_ts"]), 2),
            }
    return {
        "tool": "llama-bench",
        "wall_s": round(wall_s, 2),
        "prefill_by_len": pp,
        "decode": tg,
        "raw": rows,
    }


def run_rt_bench(rt_bin: Path, model_path: str, prompt_lens: List[int], gen_tokens: int, reps: int, ctx: int, backend: str = "llama-ref") -> dict:
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(HOME_DIR)}
    cmd = [
        str(rt_bin),
        "--backend", backend,
        "--ctx", str(ctx),
        "bench", model_path,
        "--prompt-lens", ",".join(str(x) for x in prompt_lens),
        "--gen-tokens", str(gen_tokens),
        "--reps", str(reps),
        "--json",
    ]
    out = subprocess.check_output(cmd, env=env, text=True)
    doc = json.loads(out)
    by_len = {}
    for plen in prompt_lens:
        sub = [r for r in doc["runs"] if r["prompt_len"] == plen]
        if not sub:
            continue
        by_len[plen] = {
            "reps": len(sub),
            "ttft_ms": median_iqr([r["ttft_ms"] for r in sub]),
            "prefill_tok_per_s": median_iqr([r["prefill_tok_per_s"] for r in sub]),
            "decode_tok_per_s": median_iqr([r["decode_tok_per_s"] for r in sub]),
            "p50_itl_ms": median_iqr([r["p50_itl_ms"] for r in sub]),
            "p95_itl_ms": median_iqr([r["p95_itl_ms"] for r in sub]),
            "p99_itl_ms": median_iqr([r["p99_itl_ms"] for r in sub]),
            "ipc_overhead_ms": median_iqr([r["ipc_overhead_ms"] for r in sub]),
            "wall_ms": median_iqr([r["wall_ms"] for r in sub]),
            "peak_vram_bytes": max(r["vram_used_bytes"] for r in sub),
            "peak_rss_bytes": max(r["ram_rss_bytes"] for r in sub),
        }
    return {
        "binary": str(rt_bin),
        "backend": doc["backend"],
        "model": doc["model"],
        "architecture": doc["architecture"],
        "quant": doc["quant"],
        "gpu": doc["gpu"],
        "load_time_ms": round(doc["load_time_ms"], 2),
        "cold_warmup": doc["cold_warmup"],
        "summary_by_len": by_len,
        "runs": doc["runs"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompt-lens", default="128,512,2048,8192")
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--include-standalone", action="store_true")
    ap.add_argument("--include-native-cuda", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    plens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    report = {
        "model_label": args.name,
        "model_path": args.model,
        "prompt_lens": plens,
        "gen_tokens": args.gen_tokens,
        "reps": args.reps,
        "ctx": args.ctx,
        "binary_sha256": {
            "lite_rt_bin": sha256_file(LITE_RT.parent / "bin/rt-bin"),
            "lite_worker": sha256_file(LITE_RT.parent / "bin/llama-ref-worker"),
        },
    }

    print(f"[bench:{args.name}] 1/3 direct llama-bench (reps={args.reps})...", flush=True)
    lb = run_llama_bench(args.model, plens, args.gen_tokens, args.reps)
    report["llama_bench"] = lb

    print(f"[bench:{args.name}] 2/3 rt lite (reps={args.reps})...", flush=True)
    lite = run_rt_bench(LITE_RT, args.model, plens, args.gen_tokens, args.reps, args.ctx)
    report["rt_lite"] = lite

    if args.include_standalone:
        print(f"[bench:{args.name}] 3/3 rt standalone (reps={args.reps})...", flush=True)
        report["rt_standalone"] = run_rt_bench(STD_RT, args.model, plens, args.gen_tokens, args.reps, args.ctx)

    if args.include_native_cuda:
        print(f"[bench:{args.name}] experimental native-cuda (reps=3, lens=128,512,2048)...", flush=True)
        nat_lens = [x for x in plens if x <= 2048]
        report["native_cuda"] = run_rt_bench(LITE_RT, args.model, nat_lens, args.gen_tokens, 3, args.ctx, backend="native-cuda")

    # Compute overhead % of rt_lite vs llama-bench
    overhead = {}
    lb_tg = lb["decode"]["median_ts"] if lb["decode"] else 0.0
    if 128 in lite["summary_by_len"] and lb_tg > 0:
        rt_tg = lite["summary_by_len"][128]["decode_tok_per_s"]["median"]
        overhead["decode_at_128_vs_llama_bench_pct"] = round(((lb_tg - rt_tg) / lb_tg) * 100.0, 2)
    pp_oh = {}
    for plen in plens:
        if plen in lb["prefill_by_len"] and plen in lite["summary_by_len"]:
            lb_pp = lb["prefill_by_len"][plen]["median_ts"]
            rt_pp = lite["summary_by_len"][plen]["prefill_tok_per_s"]["median"]
            if lb_pp > 0:
                pp_oh[str(plen)] = round(((lb_pp - rt_pp) / lb_pp) * 100.0, 2)
    overhead["prefill_vs_llama_bench_pct"] = pp_oh
    report["overhead_summary"] = overhead

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[bench:{args.name}] DONE -> {out_p} | overhead={overhead}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
