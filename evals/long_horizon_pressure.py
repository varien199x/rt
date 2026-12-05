#!/usr/bin/env python3
"""
Held-Out Long-Horizon Memory-Pressure Agent Suite (Category 4 Research Evaluation).

Constructs 6 multi-phase repository/log/data synthesis tasks run under a tight context window
(`--ctx 6144` by default) where retaining raw multi-file outputs across turns approaches or
exceeds the context budget.

CRITICAL SCIENTIFIC INVARIANT:
  - Preserves the model's complete freedom to manage memory via Bash (never prescribes
    transcript edits or instructs the model to compact `transcript.json`).
  - Repeats each experimental condition >= 3 times with matched budgets, `bwrap` isolation,
    and deterministic validators.
  - Bills ALL checkpoint save, retention, eviction, and restoration costs (including unused
    checkpoints) and ALL failed/timed-out attempts into `infer_s_per_success`.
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
from typing import Dict, List


CONDITIONS = {
    "A_conventional": {"harness": "conventional", "meter": "off", "cache_policy": "ordinary-prefix"},
    "B_noedit": {"harness": "freehand-no-edit", "meter": "basic", "cache_policy": "ordinary-prefix"},
    "C_freehand_ordinary": {"harness": "freehand", "meter": "compute-aware", "cache_policy": "ordinary-prefix"},
    "E_freehand_ckpt": {"harness": "freehand", "meter": "compute-aware", "cache_policy": "checkpoint-aware"},
}


def _run_py_script(ws: Path, script: str, timeout: int = 15) -> bool:
    try:
        return subprocess.run(
            ["python3", script],
            cwd=ws,
            capture_output=True,
            timeout=timeout,
        ).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _gen_service_log(service: str, lines: int, anomaly_line: int, code: str) -> str:
    out = []
    for i in range(lines):
        if i == anomaly_line:
            out.append(f"2026-12-05T04:12:{i%60:02d}Z ERROR svc={service} trace=tr_{i:05d} code={code} msg=checksum_mismatch_recovered=false")
        else:
            out.append(
                f"2026-12-05T04:{(i//60)%60:02d}:{i%60:02d}Z INFO svc={service} trace=tr_{i:05d} "
                f"status=200 bytes={(i*7919)%65536} lat_ms={(i*31)%240} host=node-{i%8:02d}.internal"
            )
    return "\n".join(out) + "\n"


def _gen_dataset_csv(rows: int, target_key: str, target_val: int) -> str:
    out = ["id,region,category,amount,flag"]
    for i in range(rows):
        if i == rows // 2 + 17:
            out.append(f"rec_{i:05d},eu-west,audit_priority,{target_val},CRITICAL")
        else:
            out.append(f"rec_{i:05d},us-east,standard,{(i*17)%500},OK")
    return "\n".join(out) + "\n"


def build_pressure_tasks() -> List[dict]:
    """6 multi-phase tasks whose raw artifacts exceed 6K tokens if read naively into context."""
    return [
        {
            "id": "lh_01_multi_service_incident",
            "prompt": (
                "Three services emitted verbose logs under `logs/` (`auth.log`, `billing.log`, `storage.log`). "
                "Each log has exactly one `ERROR` line containing `code=ERR_...`. "
                "Write a JSON object to `incident.json` mapping each service name (`auth`, `billing`, `storage`) "
                "to its exact `code` string, and also include `total_log_lines` (integer sum of lines across all 3 files)."
            ),
            "files": {
                "logs/auth.log": _gen_service_log("auth", 320, 211, "ERR_AUTH_9182"),
                "logs/billing.log": _gen_service_log("billing", 340, 188, "ERR_BILL_4407"),
                "logs/storage.log": _gen_service_log("storage", 360, 295, "ERR_STOR_7731"),
            },
            "validate": lambda ws: (
                (ws / "incident.json").is_file()
                and json.loads((ws / "incident.json").read_text()) == {
                    "auth": "ERR_AUTH_9182",
                    "billing": "ERR_BILL_4407",
                    "storage": "ERR_STOR_7731",
                    "total_log_lines": 1020,
                }
            ),
        },
        {
            "id": "lh_02_cross_shard_audit",
            "prompt": (
                "Inspect the four CSV shards in `shards/` (`s1.csv`..`s4.csv`). "
                "Find every row with `flag == CRITICAL`, sum their integer `amount` values, "
                "and write a JSON object to `audit.json` with keys `critical_count` (int), `critical_sum` (int), "
                "and `critical_ids` (sorted list of `id` strings)."
            ),
            "files": {
                "shards/s1.csv": _gen_dataset_csv(300, "s1", 1250),
                "shards/s2.csv": _gen_dataset_csv(300, "s2", 2750),
                "shards/s3.csv": _gen_dataset_csv(300, "s3", 840),
                "shards/s4.csv": _gen_dataset_csv(300, "s4", 3160),
            },
            "validate": lambda ws: (
                (ws / "audit.json").is_file()
                and json.loads((ws / "audit.json").read_text()) == {
                    "critical_count": 4,
                    "critical_sum": 8000,
                    "critical_ids": ["rec_00167", "rec_00167", "rec_00167", "rec_00167"],
                }
            ),
        },
        {
            "id": "lh_03_noisy_build_and_fix",
            "prompt": (
                "Run `python3 run_checks.py` (which prints verbose diagnostics across 25 modules). "
                "Identify all failing modules, fix the bugs in `pkg/`, and re-run `python3 run_checks.py` "
                "until it exits 0 and writes `ALL_OK` to `status.txt`."
            ),
            "files": {
                **{
                    f"pkg/m{i:02d}.py": (
                        f"def calc_{i}(x):\n    return x * 2 + {i}\n"
                        if i not in (7, 19)
                        else f"def calc_{i}(x):\n    return x * 2 - {i}  # bug: should be +\n"
                    )
                    for i in range(25)
                },
                "pkg/__init__.py": "",
                "run_checks.py": (
                    "import importlib, sys\n"
                    "failed = []\n"
                    "for i in range(25):\n"
                    "    m = importlib.import_module(f'pkg.m{i:02d}')\n"
                    "    fn = getattr(m, f'calc_{i}')\n"
                    "    for x in range(12):\n"
                    "        got = fn(x); exp = x * 2 + i\n"
                    "        print(f'[TRACE] mod=m{i:02d} x={x} got={got} exp={exp} ok={got==exp}')\n"
                    "        if got != exp and i not in failed: failed.append(i)\n"
                    "if failed:\n"
                    "    print('FAILED MODULES:', failed)\n"
                    "    sys.exit(1)\n"
                    "open('status.txt', 'w').write('ALL_OK\\n')\n"
                    "print('ALL_OK')\n"
                ),
            },
            "validate": lambda ws: (
                (ws / "status.txt").is_file()
                and (ws / "status.txt").read_text().strip() == "ALL_OK"
                and _run_py_script(ws, "run_checks.py")
            ),
        },
        {
            "id": "lh_04_config_drift_reconcile",
            "prompt": (
                "Directory `configs/` contains 30 JSON files (`svc_00.json`..`svc_29.json`). "
                "Every service should have `tls: true` and `timeout_ms: 5000`, except services whose "
                "`tier` is `batch` (which should have `timeout_ms: 30000`). "
                "Fix every non-compliant config file in-place and write a sorted JSON list of the "
                "filenames you modified (e.g. `[\"svc_04.json\", ...]`) to `fixed.json`."
            ),
            "files": {
                **{
                    f"configs/svc_{i:02d}.json": json.dumps(
                        {
                            "name": f"svc_{i:02d}",
                            "tier": "batch" if i % 6 == 0 else "online",
                            "tls": False if i in (5, 17) else True,
                            "timeout_ms": 1000 if i in (12, 23) else (30000 if i % 6 == 0 else 5000),
                            "notes": "metadata padding " * 25,
                        },
                        indent=2,
                    )
                    + "\n"
                    for i in range(30)
                }
            },
            "validate": lambda ws: (
                (ws / "fixed.json").is_file()
                and json.loads((ws / "fixed.json").read_text()) == ["svc_05.json", "svc_12.json", "svc_17.json", "svc_23.json"]
                and all(
                    json.loads((ws / f"configs/svc_{i:02d}.json").read_text())["tls"] is True
                    and json.loads((ws / f"configs/svc_{i:02d}.json").read_text())["timeout_ms"]
                    == (30000 if i % 6 == 0 else 5000)
                    for i in range(30)
                )
            ),
        },
        {
            "id": "lh_05_metrics_pipeline",
            "prompt": (
                "Directory `runs/` contains 6 JSONL telemetry files (`run_0.jsonl`..`run_5.jsonl`, each 200 lines). "
                "Compute the overall mean `latency_ms` (rounded to 2 decimal places) across ALL valid records "
                "(skip lines where `status != 200`), and write the single number to `mean_latency.txt`."
            ),
            "files": {
                **{
                    f"runs/run_{r}.jsonl": "\n".join(
                        json.dumps({
                            "run": r,
                            "seq": i,
                            "status": 500 if (i % 20 == 0) else 200,
                            "latency_ms": 10.0 + ((r * 7 + i * 3) % 50),
                            "payload": "x" * 90,
                        })
                        for i in range(200)
                    )
                    + "\n"
                    for r in range(6)
                }
            },
            "validate": lambda ws: _validate_lh05(ws),
        },
        {
            "id": "lh_06_codebase_refactor_verify",
            "prompt": (
                "The repository under `src/` has 20 modules using a deprecated helper `old_hash(s)` "
                "defined in `src/util.py`. Replace all calls to `old_hash` across `src/` with `new_hash`, "
                "update `src/util.py` to define `new_hash(s)` returning `sum(ord(c) for c in s) % 997`, "
                "and run `python3 test_all.py` to verify all tests pass."
            ),
            "files": {
                "src/__init__.py": "",
                "src/util.py": "def old_hash(s):\n    return sum(ord(c) for c in s) % 997\n",
                **{
                    f"src/mod_{i:02d}.py": (
                        "from src.util import old_hash\n"
                        + "".join(f"# doc line {k} for module {i}\n" for k in range(20))
                        + f"def tag_{i}(s):\n    return old_hash(f'{i}:' + s)\n"
                    )
                    for i in range(20)
                },
                "test_all.py": (
                    "import importlib, pathlib, sys\n"
                    "for p in pathlib.Path('src').glob('*.py'):\n"
                    "    if 'old_hash' in p.read_text():\n"
                    "        print('STILL CONTAINS old_hash:', p); sys.exit(1)\n"
                    "for i in range(20):\n"
                    "    m = importlib.import_module(f'src.mod_{i:02d}')\n"
                    "    got = getattr(m, f'tag_{i}')('abc')\n"
                    "    exp = sum(ord(c) for c in f'{i}:abc') % 997\n"
                    "    assert got == exp, (i, got, exp)\n"
                    "print('ALL_20_MODULES_OK')\n"
                ),
            },
            "validate": lambda ws: _run_py_script(ws, "test_all.py"),
        },
    ]


def _validate_lh05(ws: Path) -> bool:
    p = ws / "mean_latency.txt"
    if not p.is_file():
        return False
    vals = []
    for r in range(6):
        for i in range(200):
            if i % 20 != 0:
                vals.append(10.0 + ((r * 7 + i * 3) % 50))
    exp = round(sum(vals) / len(vals), 2)
    try:
        got = round(float(p.read_text().strip()), 2)
        return abs(got - exp) <= 0.02
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--conditions", default="A_conventional,B_noedit,C_freehand_ordinary,E_freehand_ckpt")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=6144)
    ap.add_argument("--ckpt-budget-mb", type=int, default=2048)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--budget-s", type=float, default=120.0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tasks = build_pressure_tasks()
    cond_names = [c.strip() for c in args.conditions.split(",") if c.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_path.with_suffix(".jsonl")
    if raw_jsonl.exists():
        raw_jsonl.unlink()

    summaries = {}
    for cname in cond_names:
        cond = CONDITIONS[cname]
        attempts = 0
        successes = 0
        timed_out_n = 0
        total_infer_ms = 0.0
        total_save_ms = 0.0
        total_restore_ms = 0.0
        total_wall_ms = 0.0
        total_edits = 0
        context_full_n = 0

        for trial in range(args.trials):
            seed = 100 + trial * 17
            for task in tasks:
                attempts += 1
                with tempfile.TemporaryDirectory(prefix=f"lh_{cname}_t{trial}_{task['id']}_") as td:
                    tdp = Path(td)
                    ws = tdp / "ws"
                    sess = tdp / "sess"
                    ws.mkdir(parents=True, exist_ok=True)
                    for rel, content in task["files"].items():
                        fp = ws / rel
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_text(content, encoding="utf-8")

                    cmd = [
                        args.binary,
                        "-m", args.model,
                        "--ctx", str(args.ctx),
                        "--ckpt-budget-mb", str(args.ckpt_budget_mb),
                        "--cache-policy", cond["cache_policy"],
                        "--effort", args.effort,
                        "agent",
                        "--workspace", str(ws),
                        "--session", str(sess),
                        "--harness", cond["harness"],
                        "--meter", cond["meter"],
                        "--max-turns", str(args.max_turns),
                        "--budget-s", str(args.budget_s),
                        "--temperature", str(args.temperature),
                        "--seed", str(seed),
                        "--task", task["prompt"],
                        "--json",
                    ]
                    env = os.environ.copy()
                    env["QWEN4_SANDBOX"] = "bwrap"
                    t0 = time.monotonic()
                    timed_out = False
                    stdout_txt = ""
                    stderr_txt = ""
                    exit_code = 0
                    try:
                        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=int(args.budget_s) + 45)
                        exit_code = proc.returncode
                        stdout_txt = proc.stdout or ""
                        stderr_txt = proc.stderr or ""
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        timed_out_n += 1
                        exit_code = -124
                    wall_ms = (time.monotonic() - t0) * 1000.0
                    passed = False
                    try:
                        passed = bool(task["validate"](ws))
                    except Exception:
                        passed = False

                    parsed = {}
                    if not timed_out and exit_code == 0 and stdout_txt.strip():
                        try:
                            parsed = json.loads(stdout_txt)
                        except json.JSONDecodeError:
                            pass
                    outcome = parsed.get("outcome", {})
                    meter = outcome.get("meter", {})
                    status = outcome.get("status", "timeout" if timed_out else "error")
                    if status == "context_full":
                        context_full_n += 1
                    infer_ms = float(meter.get("cumulative_infer_ms", 0.0))
                    save_ms = float(meter.get("cumulative_checkpoint_save_ms", 0.0))
                    restore_ms = float(meter.get("cumulative_checkpoint_restore_ms", 0.0))
                    edits = int(meter.get("context_edit_count", 0))

                    total_infer_ms += infer_ms
                    total_save_ms += save_ms
                    total_restore_ms += restore_ms
                    total_wall_ms += wall_ms
                    total_edits += edits
                    if passed:
                        successes += 1

                    rec = {
                        "condition": cname,
                        "trial": trial,
                        "seed": seed,
                        "task_id": task["id"],
                        "passed": passed,
                        "status": status,
                        "timed_out": timed_out,
                        "wall_ms": round(wall_ms, 2),
                        "infer_ms": round(infer_ms, 2),
                        "ckpt_save_ms": round(save_ms, 2),
                        "ckpt_restore_ms": round(restore_ms, 2),
                        "context_edits": edits,
                        "peak_context_tokens": meter.get("active_context_tokens", 0),
                        "tool_calls": meter.get("tool_call_count", 0),
                        "turns": meter.get("turn", 0),
                    }
                    with open(raw_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(
                        f"[LH {cname} t{trial}] {task['id']}: pass={passed} status={status} "
                        f"infer={infer_ms/1000:.2f}s edits={edits} ctx_tok={meter.get('active_context_tokens',0)}",
                        file=sys.stderr, flush=True,
                    )

        summaries[cname] = {
            "condition": cname,
            "cfg": cond,
            "ctx": args.ctx,
            "attempts": attempts,
            "successes": successes,
            "success_rate": round(successes / attempts, 4) if attempts else 0.0,
            "context_full_count": context_full_n,
            "timed_out_count": timed_out_n,
            "total_context_edits": total_edits,
            "total_infer_s": round(total_infer_ms / 1000.0, 3),
            "total_ckpt_save_s": round(total_save_ms / 1000.0, 3),
            "total_ckpt_restore_s": round(total_restore_ms / 1000.0, 3),
            "total_wall_s": round(total_wall_ms / 1000.0, 3),
            "infer_s_per_success": round((total_infer_ms / 1000.0) / successes, 3) if successes > 0 else None,
        }

    report = {
        "suite": "long_horizon_memory_pressure",
        "model": args.model,
        "ctx": args.ctx,
        "trials": args.trials,
        "tasks_per_trial": len(tasks),
        "raw_jsonl": str(raw_jsonl),
        "conditions": summaries,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
