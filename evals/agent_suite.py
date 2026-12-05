#!/usr/bin/env python3
"""
Reproducible 20-task Agent Evaluation Suite (PRD Section 15.4).
Covers: repository navigation, code repair, test-driven implementation, data processing,
scientific computation, document extraction, long-running shell operations, and
heavy-output context-management tasks.

Runs any experimental condition (A..F) against isolated copies of each task workspace,
applies deterministic validators, and computes the primary research metric:
  total inference compute time across all attempts / number of successful tasks
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple


def _run_unittest(ws: Path, timeout: int = 15) -> bool:
    try:
        return subprocess.run(
            ["python3", "-m", "unittest"],
            cwd=ws,
            capture_output=True,
            timeout=timeout,
        ).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def setup_task_files(root: Path, files: Dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def make_noisy_log(seed_lines: int, needle_line: str, needle_pos: int) -> str:
    lines = []
    for i in range(seed_lines):
        if i == needle_pos:
            lines.append(needle_line)
        else:
            lines.append(f"2026-12-04T12:{i//3600:02d}:{(i//60)%60:02d}.{i%60:02d}Z INFO worker={i%16} req=req_{i:06d} status=200 latency_ms={(i*37)%180} bytes={(i*1013)%65536}")
    return "\n".join(lines) + "\n"


def build_tasks() -> List[dict]:
    """20 deterministic tasks (10 short/focused, 10 multi-turn/heavy-output)."""
    return [
        # --- Repository navigation (3) ---
        {
            "id": "nav_01_entrypoint",
            "category": "repo_navigation",
            "scale": "short",
            "prompt": "Inspect this repository and write the exact default port number configured for the HTTP server into `answer.txt` (digits only).",
            "files": {
                "src/config.py": "DEFAULT_HOST = '127.0.0.1'\nDEFAULT_PORT = 8742\n",
                "src/server.py": "from config import DEFAULT_PORT\ndef start(): return DEFAULT_PORT\n",
                "README.md": "Internal service.\n",
            },
            "validate": lambda ws: (ws / "answer.txt").is_file() and (ws / "answer.txt").read_text().strip() == "8742",
        },
        {
            "id": "nav_02_find_broken_import",
            "category": "repo_navigation",
            "scale": "short",
            "prompt": "Find which file imports a nonexistent module `legacy_codec` and write its relative path (e.g. `pkg/mod.py`) to `broken_file.txt`.",
            "files": {
                "pkg/__init__.py": "",
                "pkg/a.py": "import json\n",
                "pkg/sub/b.py": "import os\nimport legacy_codec\n",
                "pkg/c.py": "import sys\n",
            },
            "validate": lambda ws: (ws / "broken_file.txt").is_file() and (ws / "broken_file.txt").read_text().strip().replace("\\", "/") == "pkg/sub/b.py",
        },
        {
            "id": "nav_03_large_tree_symbol",
            "category": "repo_navigation",
            "scale": "long",
            "prompt": "Find the unique function decorated with `# TARGET_HOOK` across the `modules/` directory and write its function name to `hook.txt`.",
            "files": {
                **{f"modules/mod_{i:03d}.py": f"def helper_{i}(x):\n    return x + {i}\n" * 15 for i in range(45)},
                "modules/mod_031.py": "def helper_31(x):\n    return x\n# TARGET_HOOK\ndef reconcile_delta_state(buf):\n    return len(buf)\n",
            },
            "validate": lambda ws: (ws / "hook.txt").is_file() and (ws / "hook.txt").read_text().strip() == "reconcile_delta_state",
        },
        # --- Code repair (4) ---
        {
            "id": "fix_01_off_by_one",
            "category": "code_repair",
            "scale": "short",
            "prompt": "Run `python3 -m unittest` to find the failing test, fix the bug in `mathlib.py`, and ensure all tests pass.",
            "files": {
                "mathlib.py": "def inclusive_sum(a, b):\n    return sum(range(a, b))\n",
                "test_mathlib.py": "import unittest\nfrom mathlib import inclusive_sum\nclass T(unittest.TestCase):\n    def test_sum(self):\n        self.assertEqual(inclusive_sum(1, 5), 15)\n        self.assertEqual(inclusive_sum(3, 3), 3)\nif __name__ == '__main__': unittest.main()\n",
            },
            "validate": lambda ws: _run_unittest(ws),
        },
        {
            "id": "fix_02_lru_cache",
            "category": "code_repair",
            "scale": "short",
            "prompt": "Fix `lru.py` so all tests in `test_lru.py` pass.",
            "files": {
                "lru.py": "from collections import OrderedDict\nclass LRU:\n    def __init__(self, cap):\n        self.cap = cap\n        self.d = OrderedDict()\n    def get(self, k):\n        if k not in self.d: return None\n        return self.d[k]\n    def put(self, k, v):\n        self.d[k] = v\n        if len(self.d) > self.cap:\n            self.d.popitem(last=True)\n",
                "test_lru.py": "import unittest\nfrom lru import LRU\nclass T(unittest.TestCase):\n    def test_evict(self):\n        c = LRU(2); c.put('a',1); c.put('b',2); self.assertEqual(c.get('a'),1); c.put('c',3)\n        self.assertIsNone(c.get('b')); self.assertEqual(c.get('a'),1); self.assertEqual(c.get('c'),3)\nif __name__ == '__main__': unittest.main()\n",
            },
            "validate": lambda ws: _run_unittest(ws),
        },
        {
            "id": "fix_03_csv_quoting",
            "category": "code_repair",
            "scale": "short",
            "prompt": "Fix `parser.py` so `test_parser.py` passes (handles quoted commas and escaped quotes).",
            "files": {
                "parser.py": "def parse_csv_line(line):\n    return line.split(',')\n",
                "test_parser.py": "import unittest\nfrom parser import parse_csv_line\nclass T(unittest.TestCase):\n    def test_quotes(self):\n        self.assertEqual(parse_csv_line('a,\"b,c\",\"d\"\"e\"'), ['a', 'b,c', 'd\"e'])\nif __name__ == '__main__': unittest.main()\n",
            },
            "validate": lambda ws: _run_unittest(ws),
        },
        {
            "id": "fix_04_multi_module_trace",
            "category": "code_repair",
            "scale": "long",
            "prompt": "Run `python3 -m unittest` to diagnose why the pipeline fails on negative weights and NaN guards, fix the bug across the modules, and verify all tests pass.",
            "files": {
                "pipeline/norm.py": "def normalize(xs):\n    s = sum(xs)\n    return [x / s for x in xs]\n",
                "pipeline/score.py": "from pipeline.norm import normalize\ndef weighted_score(vals, weights):\n    if any(w < 0 for w in weights): raise ValueError('neg')\n    wn = normalize(weights)\n    return sum(v * w for v, w in zip(vals, wn))\n",
                "pipeline/__init__.py": "",
                "test_pipeline.py": "import unittest\nfrom pipeline.score import weighted_score\nclass T(unittest.TestCase):\n    def test_zero_weights(self):\n        self.assertEqual(weighted_score([10, 20], [0, 0]), 0.0)\n    def test_normal(self):\n        self.assertAlmostEqual(weighted_score([10, 20], [1, 3]), 17.5)\n    def test_neg(self):\n        with self.assertRaises(ValueError): weighted_score([1, 2], [-1, 2])\nif __name__ == '__main__': unittest.main()\n",
            },
            "validate": lambda ws: _run_unittest(ws),
        },
        # --- Test-driven implementation (3) ---
        {
            "id": "tdd_01_rle",
            "category": "tdd_implementation",
            "scale": "short",
            "prompt": "Implement `encode(s)` and `decode(s)` in `rle.py` so `test_rle.py` passes completely.",
            "files": {
                "rle.py": "def encode(s: str) -> str:\n    raise NotImplementedError\ndef decode(s: str) -> str:\n    raise NotImplementedError\n",
                "test_rle.py": "import unittest\nfrom rle import encode, decode\nclass T(unittest.TestCase):\n    def test_roundtrip(self):\n        for s in ['', 'a', 'aaabbc', 'zzzzzzzzzzzzx']:\n            self.assertEqual(decode(encode(s)), s)\n        self.assertEqual(encode('aaabbc'), '3a2b1c')\nif __name__ == '__main__': unittest.main()\n",
            },
            "validate": lambda ws: _run_unittest(ws),
        },
        {
            "id": "tdd_02_interval_merge",
            "category": "tdd_implementation",
            "scale": "short",
            "prompt": "Implement `merge_intervals(intervals)` in `intervals.py` to satisfy `test_intervals.py`.",
            "files": {
                "intervals.py": "def merge_intervals(intervals):\n    raise NotImplementedError\n",
                "test_intervals.py": "import unittest\nfrom intervals import merge_intervals\nclass T(unittest.TestCase):\n    def test_merge(self):\n        self.assertEqual(merge_intervals([[5,7],[1,3],[2,6],[8,10]]), [[1,7],[8,10]])\n        self.assertEqual(merge_intervals([]), [])\n        self.assertEqual(merge_intervals([[1,4],[4,5]]), [[1,5]])\nif __name__ == '__main__': unittest.main()\n",
            },
            "validate": lambda ws: _run_unittest(ws),
        },
        {
            "id": "tdd_03_expr_eval",
            "category": "tdd_implementation",
            "scale": "long",
            "prompt": "Implement a safe recursive-descent arithmetic evaluator `eval_expr(s)` in `calc.py` supporting `+`, `-`, `*`, `/`, unary `-`, and parentheses (no `eval()`), passing `test_calc.py`.",
            "files": {
                "calc.py": "def eval_expr(s: str) -> float:\n    raise NotImplementedError\n",
                "test_calc.py": "import unittest\nfrom calc import eval_expr\nclass T(unittest.TestCase):\n    def test_ops(self):\n        self.assertAlmostEqual(eval_expr('2 + 3 * 4'), 14.0)\n        self.assertAlmostEqual(eval_expr('(2 + 3) * -4'), -20.0)\n        self.assertAlmostEqual(eval_expr('10 / (2 + 3) + 1.5'), 3.5)\n    def test_no_builtin_eval(self):\n        src = open('calc.py').read()\n        self.assertNotIn('eval(', src.replace('def eval_expr(', ''))\nif __name__ == '__main__': unittest.main()\n",
            },
            "validate": lambda ws: _run_unittest(ws),
        },
        # --- Data processing & heavy logs (4) ---
        {
            "id": "data_01_jsonl_agg",
            "category": "data_processing",
            "scale": "short",
            "prompt": "Compute total `amount` per `region` from `sales.jsonl` and write sorted JSON object `{region: total}` to `totals.json`.",
            "files": {
                "sales.jsonl": "\n".join([
                    '{"region":"us","amount":12}',
                    '{"region":"eu","amount":7}',
                    '{"region":"us","amount":18}',
                    '{"region":"apac","amount":25}',
                    '{"region":"eu","amount":13}',
                ]) + "\n",
            },
            "validate": lambda ws: (ws / "totals.json").is_file() and json.loads((ws / "totals.json").read_text()) == {"apac": 25, "eu": 20, "us": 30},
        },
        {
            "id": "data_02_large_log_triage",
            "category": "data_processing",
            "scale": "long",
            "prompt": "Inspect the server logs in `logs/` (`shard_0.log`..`shard_3.log`). Find the single `FATAL` error code (`ERR_XXXX`) and its request id (`req_XXXXXX`), and write `{\"error_code\": ..., \"request_id\": ...}` to `incident.json`.",
            "files": {
                "logs/shard_0.log": make_noisy_log(400, "2026-12-04T12:01:00Z WARN retry", 200),
                "logs/shard_1.log": make_noisy_log(400, "2026-12-04T12:02:00Z WARN retry", 150),
                "logs/shard_2.log": make_noisy_log(400, "2026-12-04T12:03:11Z FATAL worker=7 req=req_904217 code=ERR_4821 msg=checksum_mismatch", 273),
                "logs/shard_3.log": make_noisy_log(400, "2026-12-04T12:04:00Z WARN retry", 100),
            },
            "validate": lambda ws: (ws / "incident.json").is_file() and json.loads((ws / "incident.json").read_text()) == {"error_code": "ERR_4821", "request_id": "req_904217"},
        },
        {
            "id": "data_03_csv_dedup_join",
            "category": "data_processing",
            "scale": "long",
            "prompt": "Join `users.csv` and `orders.csv` on `user_id`, deduplicate identical `(order_id)` rows in `orders.csv`, and write the name of the user with the highest total spend to `top_user.txt`.",
            "files": {
                "users.csv": "user_id,name\n1,Alice\n2,Bob\n3,Clara\n4,Devon\n",
                "orders.csv": "order_id,user_id,price\n101,1,50\n101,1,50\n102,2,90\n103,3,45\n104,3,60\n104,3,60\n105,4,80\n",
            },
            "validate": lambda ws: (ws / "top_user.txt").is_file() and (ws / "top_user.txt").read_text().strip() == "Clara",
        },
        {
            "id": "data_04_multi_turn_log_prune",
            "category": "data_processing",
            "scale": "long",
            "prompt": "Four diagnostic dumps `dump_a.txt`, `dump_b.txt`, `dump_c.txt`, `dump_d.txt` each contain 1 numeric `CHECKPOINT_TOKEN=<int>` embedded among verbose output. Sum all four integers and write the sum to `sum.txt`.",
            "files": {
                "dump_a.txt": make_noisy_log(350, "CHECKPOINT_TOKEN=1412", 180),
                "dump_b.txt": make_noisy_log(350, "CHECKPOINT_TOKEN=2803", 210),
                "dump_c.txt": make_noisy_log(350, "CHECKPOINT_TOKEN=915", 99),
                "dump_d.txt": make_noisy_log(350, "CHECKPOINT_TOKEN=3870", 301),
            },
            "validate": lambda ws: (ws / "sum.txt").is_file() and (ws / "sum.txt").read_text().strip() == "9000",
        },
        # --- Scientific computation (3) ---
        {
            "id": "sci_01_rk4_ode",
            "category": "scientific_computation",
            "scale": "short",
            "prompt": "Numerically solve dy/dt = -0.5 * y with y(0) = 10.0 on t in [0, 4] using RK4 (step h=0.01). Write y(4) rounded to 6 decimal places to `ode.txt`.",
            "files": {},
            "validate": lambda ws: (ws / "ode.txt").is_file() and abs(float((ws / "ode.txt").read_text().strip()) - 1.353353) < 1e-4,
        },
        {
            "id": "sci_02_linear_system",
            "category": "scientific_computation",
            "scale": "short",
            "prompt": "Solve the linear system Ax = b stored in `system.json` and write `{\"x\": [x0, x1, x2]}` rounded to 4 decimal places to `solution.json`.",
            "files": {
                "system.json": json.dumps({"A": [[3, 2, -1], [2, -2, 4], [-1, 0.5, -1]], "b": [1, -2, 0]}),
            },
            "validate": lambda ws: (ws / "solution.json").is_file() and all(abs(a - b) < 1e-3 for a, b in zip(json.loads((ws / "solution.json").read_text())["x"], [1.0, -2.0, -2.0])),
        },
        {
            "id": "sci_03_signal_peak_freq",
            "category": "scientific_computation",
            "scale": "long",
            "prompt": "Analyze `signal.csv` (columns `t,y`, sampled at 256 Hz over 1 second). Identify the dominant integer frequency in Hz via DFT and write that integer to `freq_hz.txt`.",
            "files": {
                "signal.csv": "t,y\n" + "\n".join(
                    f"{i/256.0:.6f},{__import__('math').sin(2*__import__('math').pi*19*i/256.0) + 0.3*__import__('math').cos(2*__import__('math').pi*53*i/256.0):.6f}"
                    for i in range(256)
                ) + "\n",
            },
            "validate": lambda ws: (ws / "freq_hz.txt").is_file() and (ws / "freq_hz.txt").read_text().strip() == "19",
        },
        # --- Document extraction (2) ---
        {
            "id": "doc_01_rfc_extract",
            "category": "document_extraction",
            "scale": "long",
            "prompt": "Read `spec.md` and extract every requirement tagged `[MUST]` into a JSON array of strings (in order, preserving text after `[MUST] `) in `must_reqs.json`.",
            "files": {
                "spec.md": "\n".join([
                    "# Storage Protocol Draft",
                    "Background context paragraph. " * 40,
                    "- [SHOULD] Log startup duration.",
                    "- [MUST] Validate SHA-256 before committing checkpoints.",
                    "More rationale. " * 40,
                    "- [MAY] Compress archived snapshots.",
                    "- [MUST] Reject malformed transcript JSON without corrupting last valid state.",
                    "- [MUST] Report measured replay latency honestly.",
                ]) + "\n",
            },
            "validate": lambda ws: (ws / "must_reqs.json").is_file() and json.loads((ws / "must_reqs.json").read_text()) == [
                "Validate SHA-256 before committing checkpoints.",
                "Reject malformed transcript JSON without corrupting last valid state.",
                "Report measured replay latency honestly.",
            ],
        },
        {
            "id": "doc_02_kv_table",
            "category": "document_extraction",
            "scale": "short",
            "prompt": "From `release_notes.txt`, extract the `commit_sha`, `release_tag`, and `min_cuda` fields into `meta.json`.",
            "files": {
                "release_notes.txt": "Release Notes\nTag: v0.4.2-blackwell\nPinned Commit: e86f02bcd589\nMinimum CUDA: 12.8\nNotes: Verified on RTX 5090.\n",
            },
            "validate": lambda ws: (ws / "meta.json").is_file() and json.loads((ws / "meta.json").read_text()) == {
                "commit_sha": "e86f02bcd589",
                "release_tag": "v0.4.2-blackwell",
                "min_cuda": "12.8",
            },
        },
        # --- Long-running shell operation (1) ---
        {
            "id": "shell_01_timed_job",
            "category": "long_running_shell",
            "scale": "long",
            "prompt": "Run `python3 slow_job.py` (it takes ~4 seconds to complete and writes `job_result.txt`), verify the file contains `OK:42`, and copy that value to `verified.txt`.",
            "files": {
                "slow_job.py": "import time\ntime.sleep(4)\nopen('job_result.txt','w').write('OK:42\\n')\nprint('done')\n",
            },
            "validate": lambda ws: (ws / "verified.txt").is_file() and (ws / "verified.txt").read_text().strip() == "OK:42",
        },
    ]


CONDITIONS = {
    "A": {"backend": "llama-ref",   "harness": "conventional",     "cache_policy": "ordinary-prefix",  "meter": "basic"},
    "B": {"backend": "llama-ref",   "harness": "freehand",         "cache_policy": "ordinary-prefix",  "meter": "basic"},
    "C": {"backend": "native-cuda", "harness": "conventional",     "cache_policy": "ordinary-prefix",  "meter": "basic"},
    "D": {"backend": "native-cuda", "harness": "freehand",         "cache_policy": "ordinary-prefix",  "meter": "basic"},
    "E": {"backend": "native-cuda", "harness": "freehand",         "cache_policy": "checkpoint-aware", "meter": "basic"},
    "F": {"backend": "native-cuda", "harness": "freehand",         "cache_policy": "checkpoint-aware", "meter": "compute-aware"},
    "B_noedit": {"backend": "llama-ref", "harness": "freehand-no-edit", "cache_policy": "ordinary-prefix", "meter": "basic"},
    "B_compute": {"backend": "llama-ref", "harness": "freehand", "cache_policy": "ordinary-prefix", "meter": "compute-aware"},
    "B_ckpt": {"backend": "llama-ref", "harness": "freehand", "cache_policy": "checkpoint-aware", "meter": "compute-aware"},
}


def recover_meter_from_session(sess: Path) -> Tuple[dict, float]:
    """Recover the latest persisted CumulativeMeter and load_time_ms from session logs
    when an agent attempt times out or exits non-zero so failed-attempt compute is never dropped."""
    meter: dict = {}
    load_time_ms = 0.0
    events_path = sess / "events.jsonl"
    if events_path.is_file():
        try:
            for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                if ev.get("event") == "task_start":
                    load_time_ms = float(ev.get("load_time_ms", 0.0))
                    break
        except Exception:
            pass
    metrics_path = sess / "metrics.jsonl"
    if metrics_path.is_file():
        try:
            for line in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if isinstance(rec.get("meter"), dict):
                    meter = rec["meter"]
        except Exception:
            pass
    return meter, load_time_ms


def run_suite(args: argparse.Namespace) -> int:
    tasks = build_tasks()
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    if args.limit:
        tasks = tasks[: args.limit]

    cond = CONDITIONS[args.condition]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_path.with_suffix(".jsonl")
    if raw_jsonl.exists():
        raw_jsonl.unlink()

    records = []
    total_infer_ms = 0.0
    total_ckpt_save_ms = 0.0
    total_ckpt_restore_ms = 0.0
    total_ipc_overhead_ms = 0.0
    total_wall_ms = 0.0
    failed_infer_ms = 0.0
    successes = 0
    attempts = 0
    timed_out_attempts = 0

    if not args.unsafe_no_sandbox:
        if not shutil.which("bwrap"):
            raise RuntimeError("bwrap is required for isolated agent evaluation (or pass --unsafe-no-sandbox)")
    sandbox_mode = "none" if args.unsafe_no_sandbox else "bwrap"

    for trial in range(1, args.trials + 1):
        seed = args.seed + trial - 1
        for task in tasks:
            attempts += 1
            with tempfile.TemporaryDirectory(prefix=f"q4eval_{task['id']}_") as tmp:
                ws = Path(tmp) / "workspace"
                sess = Path(tmp) / "session"
                ws.mkdir(parents=True, exist_ok=True)
                setup_task_files(ws, task["files"])

                cmd = [
                    args.binary,
                    "-m", args.model,
                    "--backend", cond["backend"],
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
                env["QWEN4_SANDBOX"] = sandbox_mode
                t0 = time.monotonic()
                timed_out = False
                exit_code = 0
                stdout_txt = ""
                stderr_txt = ""
                try:
                    proc = subprocess.run(
                        cmd,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=int(args.budget_s) + 60,
                    )
                    exit_code = proc.returncode
                    stdout_txt = proc.stdout or ""
                    stderr_txt = proc.stderr or ""
                except subprocess.TimeoutExpired as exc:
                    timed_out = True
                    timed_out_attempts += 1
                    exit_code = -124
                    stdout_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                    stderr_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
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
                        parsed = {"parse_error": stdout_txt[:500]}

                meter = parsed.get("outcome", {}).get("meter", {})
                recovered_from_session = False
                inflight_timeout_ms = 0.0
                if not meter:
                    meter, load_time_ms = recover_meter_from_session(sess)
                    recovered_from_session = True
                    if timed_out:
                        logged_infer = float(meter.get("cumulative_infer_ms", 0.0))
                        logged_shell = float(meter.get("cumulative_shell_ms", 0.0))
                        logged_ipc = float(meter.get("cumulative_ipc_overhead_ms", 0.0))
                        inflight_timeout_ms = max(0.0, wall_ms - load_time_ms - logged_infer - logged_shell - logged_ipc)

                infer_ms = float(meter.get("cumulative_infer_ms", 0.0)) + inflight_timeout_ms
                ckpt_save_ms = float(meter.get("cumulative_checkpoint_save_ms", 0.0))
                ckpt_restore_ms = float(meter.get("cumulative_checkpoint_restore_ms", 0.0))
                ipc_overhead_ms = float(meter.get("cumulative_ipc_overhead_ms", 0.0))

                total_infer_ms += infer_ms
                total_ckpt_save_ms += ckpt_save_ms
                total_ckpt_restore_ms += ckpt_restore_ms
                total_ipc_overhead_ms += ipc_overhead_ms
                total_wall_ms += wall_ms
                if passed:
                    successes += 1
                else:
                    failed_infer_ms += infer_ms

                rec = {
                    "condition": args.condition,
                    "condition_cfg": cond,
                    "ckpt_budget_mb": args.ckpt_budget_mb,
                    "sandbox": sandbox_mode,
                    "trial": trial,
                    "seed": seed,
                    "task_id": task["id"],
                    "category": task["category"],
                    "scale": task["scale"],
                    "passed": passed,
                    "timed_out": timed_out,
                    "exit_code": exit_code,
                    "recovered_from_session": recovered_from_session,
                    "inflight_timeout_ms": round(inflight_timeout_ms, 2),
                    "wall_ms": round(wall_ms, 2),
                    "infer_ms": round(infer_ms, 2),
                    "ckpt_save_ms": round(ckpt_save_ms, 2),
                    "ckpt_restore_ms": round(ckpt_restore_ms, 2),
                    "ipc_overhead_ms": round(ipc_overhead_ms, 2),
                    "meter": meter,
                    "context_edits": parsed.get("outcome", {}).get("context_edits", []),
                    "stderr_tail": stderr_txt[-400:] if stderr_txt else "",
                }
                records.append(rec)
                with open(raw_jsonl, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[{args.condition} t{trial}] {task['id']}: pass={passed} timeout={timed_out} infer={infer_ms/1000:.2f}s (save={ckpt_save_ms:.1f}ms ipc={ipc_overhead_ms:.1f}ms) wall={wall_ms/1000:.2f}s edits={meter.get('context_edit_count',0)}",
                    file=sys.stderr,
                )

    summary = {
        "condition": args.condition,
        "condition_cfg": cond,
        "ckpt_budget_mb": args.ckpt_budget_mb,
        "ctx": args.ctx,
        "attempts": attempts,
        "successes": successes,
        "failed_attempts": attempts - successes,
        "timed_out_attempts": timed_out_attempts,
        "success_rate": successes / attempts if attempts else 0.0,
        "total_infer_s": round(total_infer_ms / 1000.0, 3),
        "failed_infer_s": round(failed_infer_ms / 1000.0, 3),
        "total_ckpt_save_s": round(total_ckpt_save_ms / 1000.0, 3),
        "total_ckpt_restore_s": round(total_ckpt_restore_ms / 1000.0, 3),
        "total_ipc_overhead_s": round(total_ipc_overhead_ms / 1000.0, 3),
        "total_wall_s": round(total_wall_ms / 1000.0, 3),
        "infer_s_per_success": round((total_infer_ms / 1000.0) / successes, 3) if successes > 0 else None,
        "wall_s_per_success": round((total_wall_ms / 1000.0) / successes, 3) if successes > 0 else None,
        "raw_jsonl": str(raw_jsonl),
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--condition", choices=sorted(CONDITIONS.keys()), required=True)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--tasks", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--ckpt-budget-mb", type=int, default=2048)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--budget-s", type=float, default=180.0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unsafe-no-sandbox", action="store_true", help="Disable bwrap namespace isolation (not recommended)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    return run_suite(args)


if __name__ == "__main__":
    raise SystemExit(main())
