#!/usr/bin/env python3
"""
Category 3 Competitive Evaluation Harness:
Compares `rt` (default `B_noedit`), `gary149/llama-agent` (`--backend local --yolo`),
and `AntigmaLabs/ante v0.4.2` (`--offline-model --permission-mode yolo`) on the EXACT same
deterministic tasks, workspaces, validators, and hardware (RTX 5090).

Also records measured unpacked/compressed footprint & dependency audits for each system.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_suite import build_tasks, setup_task_files


HOME_DIR = Path.home()
LITE_RT = os.environ.get("RT_LITE_BIN", str(HOME_DIR / "dist-v0.1.0/rt-lite/rt"))
LLAMA_AGENT_LIB = os.environ.get("LLAMA_AGENT_LIB", str(HOME_DIR / "competitors/llama-agent-build-cuda/bin"))
LLAMA_AGENT = os.environ.get("LLAMA_AGENT_BIN", str(Path(LLAMA_AGENT_LIB) / "llama-agent"))
ANTE_BIN = os.environ.get("ANTE_BIN", str(HOME_DIR / "competitors/ante-bin/ante"))
ANTE_HOME = os.environ.get("ANTE_HOME", str(HOME_DIR / "competitors/ante-home"))


def _safe_validate(task: dict, ws: Path) -> bool:
    try:
        return bool(task["validate"](ws))
    except Exception:
        return False


def run_rt_task(model: str, task: dict, ws: Path, sess: Path, budget_s: float, seed: int, effort: str) -> dict:
    cmd = [
        LITE_RT, "-m", model,
        "--ctx", "32768", "--cache-policy", "ordinary-prefix", "--effort", effort,
        "agent", "--workspace", str(ws), "--session", str(sess),
        "--harness", "freehand-no-edit", "--meter", "basic",
        "--max-turns", "16", "--budget-s", str(budget_s),
        "--temperature", "0", "--seed", str(seed),
        "--task", task["prompt"], "--json",
    ]
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(HOME_DIR), "QWEN4_SANDBOX": "bwrap"}
    t0 = time.monotonic()
    timed_out = False
    stdout_txt, stderr_txt, rc = "", "", 0
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=int(budget_s) + 45)
        rc, stdout_txt, stderr_txt = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        timed_out = True
        rc = -124
    wall_ms = (time.monotonic() - t0) * 1000.0
    passed = _safe_validate(task, ws)
    parsed = json.loads(stdout_txt) if (not timed_out and rc == 0 and stdout_txt.strip()) else {}
    meter = parsed.get("outcome", {}).get("meter", {})
    return {
        "passed": passed,
        "timed_out": timed_out,
        "exit_code": rc,
        "wall_ms": round(wall_ms, 2),
        "infer_ms": round(float(meter.get("cumulative_infer_ms", 0.0)), 2),
        "turns": meter.get("turn", 0),
        "tool_calls": meter.get("tool_call_count", 0),
        "generated_tokens": meter.get("cumulative_generated_tokens", 0),
        "prefill_tokens": meter.get("cumulative_prefill_tokens", 0),
    }


def run_llama_agent_task(model: str, task: dict, ws: Path, budget_s: float, seed: int) -> dict:
    cmd = [
        LLAMA_AGENT,
        "-m", model, "-c", "32768", "-ngl", "999",
        "--backend", "local", "--yolo",
        "--no-mcp", "--no-skills", "--no-agents-md", "--no-session",
        "--max-iterations", "16",
        "--temp", "0", "--seed", str(seed),
        "--single-turn", "--simple-io",
        "-p", task["prompt"],
    ]
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(HOME_DIR),
        "LD_LIBRARY_PATH": f"{LLAMA_AGENT_LIB}:/usr/local/cuda/lib64",
    }
    t0 = time.monotonic()
    timed_out = False
    stdout_txt, stderr_txt, rc = "", "", 0
    try:
        p = subprocess.run(cmd, cwd=str(ws), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=int(budget_s) + 45)
        rc, stdout_txt, stderr_txt = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        timed_out = True
        rc = -124
    wall_ms = (time.monotonic() - t0) * 1000.0
    passed = _safe_validate(task, ws)
    return {
        "passed": passed,
        "timed_out": timed_out,
        "exit_code": rc,
        "wall_ms": round(wall_ms, 2),
        "stdout_tail": stdout_txt[-300:],
        "stderr_tail": stderr_txt[-300:],
    }


def run_ante_task(model: str, task: dict, ws: Path, budget_s: float, effort: str) -> dict:
    ante_effort = "min" if effort == "off" else effort
    cmd = [
        ANTE_BIN,
        "--offline-model", model,
        "--effort", ante_effort,
        "--permission-mode", "yolo",
        "--no-skills", "--disable-auto-memory", "--no-session-save",
        "--output-format", "json",
        "-p", task["prompt"],
    ]
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib",
        "HOME": ANTE_HOME,
    }
    t0 = time.monotonic()
    timed_out = False
    stdout_txt, stderr_txt, rc = "", "", 0
    try:
        p = subprocess.run(cmd, cwd=str(ws), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=int(budget_s) + 60)
        rc, stdout_txt, stderr_txt = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        timed_out = True
        rc = -124
    wall_ms = (time.monotonic() - t0) * 1000.0
    passed = _safe_validate(task, ws)
    return {
        "passed": passed,
        "timed_out": timed_out,
        "exit_code": rc,
        "wall_ms": round(wall_ms, 2),
        "stdout_tail": stdout_txt[-400:],
        "stderr_tail": stderr_txt[-400:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["rt", "llama-agent", "ante"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--budget-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = build_tasks()
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    if args.limit:
        tasks = tasks[: args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_path.with_suffix(".jsonl")
    if raw_jsonl.exists():
        raw_jsonl.unlink()

    attempts = 0
    successes = 0
    timed_out_n = 0
    total_wall_ms = 0.0
    total_infer_ms = 0.0

    for trial in range(1, args.trials + 1):
        seed = args.seed + trial - 1
        for task in tasks:
            attempts += 1
            with tempfile.TemporaryDirectory(prefix=f"comp_{args.system}_{task['id']}_") as td:
                ws = Path(td) / "ws"
                sess = Path(td) / "sess"
                ws.mkdir(parents=True, exist_ok=True)
                setup_task_files(ws, task["files"])

                if args.system == "rt":
                    res = run_rt_task(args.model, task, ws, sess, args.budget_s, seed, args.effort)
                elif args.system == "llama-agent":
                    res = run_llama_agent_task(args.model, task, ws, args.budget_s, seed)
                else:
                    res = run_ante_task(args.model, task, ws, args.budget_s, args.effort)

                if res["passed"]:
                    successes += 1
                if res["timed_out"]:
                    timed_out_n += 1
                total_wall_ms += res["wall_ms"]
                total_infer_ms += res.get("infer_ms", 0.0)

                rec = {
                    "system": args.system,
                    "model": args.model,
                    "trial": trial,
                    "seed": seed,
                    "task_id": task["id"],
                    "category": task["category"],
                    **res,
                }
                with open(raw_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[{args.system} t{trial}] {task['id']}: pass={res['passed']} to={res['timed_out']} rc={res['exit_code']} wall={res['wall_ms']/1000:.2f}s",
                    file=sys.stderr, flush=True,
                )

    # Stop Ante's background router if we ran Ante so GPU VRAM is freed cleanly!
    if args.system == "ante":
        subprocess.run([ANTE_BIN, "offline", "stop"], env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": ANTE_HOME}, capture_output=True)

    summary = {
        "system": args.system,
        "model": args.model,
        "trials": args.trials,
        "attempts": attempts,
        "successes": successes,
        "timed_out": timed_out_n,
        "success_rate": round(successes / attempts, 4) if attempts else 0.0,
        "total_wall_s": round(total_wall_ms / 1000.0, 3),
        "wall_s_per_success": round((total_wall_ms / 1000.0) / successes, 3) if successes > 0 else None,
        "total_infer_s": round(total_infer_ms / 1000.0, 3) if total_infer_ms > 0 else None,
        "infer_s_per_success": round((total_infer_ms / 1000.0) / successes, 3) if (successes > 0 and total_infer_ms > 0) else None,
        "raw_jsonl": str(raw_jsonl),
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
