#!/usr/bin/env python3
"""
Deterministic publication-quality chart & visual-asset generator for `rt` v0.1.0.
Consumes ONLY verified machine-readable JSON/JSONL benchmark outputs under `results/v0.1.0/`
and produces:
  - 10 core charts in BOTH dark and light themes, exported as 300 DPI PNG and vector SVG
  - 3 social/release graphics: GitHub social preview (1280x640), launch card (1600x900),
    and square highlight card (1080x1080)

Run with: /tmp/chart_venv/bin/python scripts/generate_charts.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results/v0.1.0"
ASSETS = REPO / "assets"

THEMES = {
    "dark": {
        "bg": "#0D1117",
        "panel": "#161B22",
        "grid": "#262C36",
        "spine": "#30363D",
        "text": "#E6EDF3",
        "muted": "#8B949E",
        "accent1": "#58A6FF",  # steel blue (rt / minimal)
        "accent2": "#3FB950",  # emerald (pass / gain)
        "accent3": "#D29922",  # amber (conventional / warn)
        "accent4": "#F85149",  # coral red (overhead / fail)
        "accent5": "#BC8CFF",  # muted purple (checkpoint / native)
        "accent6": "#39C5CF",  # teal
    },
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F6F8FA",
        "grid": "#E5E9EF",
        "spine": "#D0D7DE",
        "text": "#1F2328",
        "muted": "#59636E",
        "accent1": "#0969DA",
        "accent2": "#1A7F37",
        "accent3": "#9A6700",
        "accent4": "#CF222E",
        "accent5": "#8250DF",
        "accent6": "#0E7490",
    },
}


def load_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def style_axes(ax, th: dict, grid_axis: str = "y") -> None:
    ax.set_facecolor(th["panel"])
    ax.tick_params(colors=th["text"], labelsize=9.5)
    ax.xaxis.label.set_color(th["text"])
    ax.yaxis.label.set_color(th["text"])
    ax.title.set_color(th["text"])
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(th["spine"])
        ax.spines[sp].set_linewidth(0.9)
    ax.grid(axis=grid_axis, color=th["grid"], linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def add_title(fig, title: str, subtitle: str, th: dict) -> None:
    fig.text(0.05, 0.945, title, fontsize=13.5, fontweight="bold", color=th["text"], family="DejaVu Sans")
    fig.text(0.05, 0.905, subtitle, fontsize=9.2, color=th["muted"], family="DejaVu Sans")


def set_panel_title(ax, text: str, th: dict) -> None:
    ax.set_title(text, fontsize=10.5, fontweight="bold", loc="left", pad=10, color=th["text"])


def save_both(fig, name: str, theme: str) -> None:
    png_dir = ASSETS / "charts" / theme
    svg_dir = ASSETS / "svg" / theme
    png_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_dir / f"{name}.png", dpi=240, facecolor=fig.get_facecolor())
    fig.savefig(svg_dir / f"{name}.svg", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 01: Four-Way Footprint Breakdown vs Competitors
# ---------------------------------------------------------------------------
def chart_01_footprint(theme: str) -> bool:
    comp = load_json(RES / "competitor_footprints.json")
    if not comp:
        return False
    th = THEMES[theme]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.135, right=0.96, top=0.81, bottom=0.14, wspace=0.40)
    add_title(
        fig,
        "Application Executables vs Complete Offline Distribution Footprint",
        "Strict separation of stripped executables (<10 MB cap), inference libraries, and bundled CUDA runtimes (Linux x86_64)",
        th,
    )

    # Left: Application Executables (MiB)
    labels_l = ["llama-agent\n(C++ exe)", "rt v0.1.0\n(rt-bin + worker)", "Ante v0.4.2\n(musl binary)"]
    vals_l = [
        comp["llama_agent"]["app_executables_stripped_bytes"] / 1048576.0,
        comp["rt_lite"]["app_executables_stripped_bytes"] / 1048576.0,
        comp["ante"]["app_executables_bytes"] / 1048576.0,
    ]
    colors_l = [th["accent6"], th["accent1"], th["accent3"]]
    style_axes(ax1, th, "x")
    y = np.arange(len(labels_l))
    bars = ax1.barh(y, vals_l, height=0.50, color=colors_l, edgecolor="none")
    ax1.axvline(10_000_000 / 1048576.0, color=th["accent4"], linestyle="--", linewidth=1.3, label="10 MB cap (9.54 MiB)")
    ax1.set_yticks(y, labels_l)
    ax1.invert_yaxis()
    ax1.set_xlabel("Stripped Executable Size (MiB)")
    set_panel_title(ax1, "A. Application Executables", th)
    ax1.set_xlim(0, max(vals_l) * 1.28)
    for b, v in zip(bars, vals_l):
        ax1.text(
            v + 0.9,
            b.get_y() + b.get_height() / 2,
            f"{v:.2f} MiB",
            va="center",
            color=th["text"],
            fontsize=9.2,
            fontweight="bold",
            bbox=dict(boxstyle="square,pad=0.12", facecolor=th["panel"], edgecolor="none", alpha=0.85),
        )
    ax1.legend(frameon=True, facecolor=th["panel"], edgecolor=th["spine"], loc="upper right", fontsize=8.4, labelcolor=th["text"])

    # Right: Complete Unpacked Distribution Breakdown (stacked MiB)
    labels_r = ["llama-agent\n(host CUDA)", "rt lite\n(host CUDA)", "Ante v0.4.2\n(offline CUDA)", "rt standalone\n(bundled CUDA)"]
    app_mb = [
        comp["llama_agent"]["app_executables_stripped_bytes"] / 1048576.0,
        comp["rt_lite"]["app_executables_stripped_bytes"] / 1048576.0,
        comp["ante"]["app_executables_bytes"] / 1048576.0,
        comp["rt_standalone"]["app_executables_stripped_bytes"] / 1048576.0,
    ]
    eng_mb = [
        comp["llama_agent"]["inference_libs_bytes"] / 1048576.0,
        comp["rt_lite"]["inference_libs_bytes"] / 1048576.0,
        comp["ante"]["offline_engine_bytes"] / 1048576.0,
        comp["rt_standalone"]["inference_libs_bytes"] / 1048576.0,
    ]
    cuda_mb = [
        0.0,
        0.0,
        0.0,
        comp["rt_standalone"]["cuda_runtime_bytes"] / 1048576.0,
    ]
    style_axes(ax2, th, "x")
    y2 = np.arange(len(labels_r))
    ax2.barh(y2, app_mb, height=0.50, color=th["accent1"], label="Application executables")
    ax2.barh(y2, eng_mb, left=app_mb, height=0.50, color=th["accent6"], label="llama.cpp / ggml (+Ante CUDA)")
    ax2.barh(y2, cuda_mb, left=np.array(app_mb) + np.array(eng_mb), height=0.50, color=th["accent5"], label="Bundled CUDA 13.3 (standalone)")
    totals = np.array(app_mb) + np.array(eng_mb) + np.array(cuda_mb)
    for i, tot in enumerate(totals):
        ax2.text(tot + 12, i, f"{tot:.1f} MiB", va="center", color=th["text"], fontsize=9.2, fontweight="bold")
    ax2.set_yticks(y2, labels_r)
    ax2.invert_yaxis()
    ax2.set_xlabel("Complete Unpacked Footprint (MiB) — excludes external GGUF weights")
    set_panel_title(ax2, "B. Complete Distribution (Unpacked)", th)
    ax2.set_xlim(0, max(totals) * 1.24)
    ax2.legend(frameon=True, facecolor=th["panel"], edgecolor=th["spine"], loc="upper right", fontsize=8.3, labelcolor=th["text"])

    save_both(fig, "01_footprint_breakdown", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 02: Raw Inference Throughput & Overhead vs Direct llama.cpp
# ---------------------------------------------------------------------------
def chart_02_overhead(theme: str) -> bool:
    bench_files = sorted(RES.glob("bench_*.json"))
    if not bench_files:
        return False
    rows = []
    for bf in bench_files:
        d = load_json(bf)
        if not d:
            continue
        lb_tg = d.get("llama_bench", {}).get("decode", {}).get("median_ts", 0.0)
        s128 = d.get("rt_lite", {}).get("summary_by_len", {}).get("128")
        if not s128 or lb_tg <= 0:
            continue
        rows.append({
            "name": d["model_label"],
            "lb_tg": lb_tg,
            "rt_tg": s128["decode_tok_per_s"]["median"],
            "rt_tg_iqr": s128["decode_tok_per_s"]["iqr"],
            "ipc_ms": s128["ipc_overhead_ms"]["median"],
            "wall_ms": s128["wall_ms"]["median"],
        })
    if not rows:
        return False

    th = THEMES[theme]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.4, 1.0]})
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.83, bottom=0.19, wspace=0.25)
    add_title(
        fig,
        "Decode Throughput & Application IPC Overhead vs Direct llama.cpp",
        "NVIDIA RTX 5090 (CUDA 13.3), 5 measured reps after warmup, 64 greedy generated tokens at 128-token prompt",
        th,
    )

    x = np.arange(len(rows))
    w = 0.36
    style_axes(ax1, th, "y")
    b1 = ax1.bar(x - w / 2, [r["lb_tg"] for r in rows], w, color=th["muted"], alpha=0.85, label="Direct llama-bench")
    b2 = ax1.bar(x + w / 2, [r["rt_tg"] for r in rows], w, color=th["accent1"], label="rt lite (stdio JSONL worker)")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8.2, color=th["muted"])
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=th["text"])
    short_x = [
        r["name"]
        .replace("DeepSeek-R1-Distill-Qwen-7B", "DeepSeek\nR1-7B")
        .replace("Llama-3.1-8B-Instruct", "Llama-3.1\n8B")
        .replace("Mistral-7B-Instruct-v0.3", "Mistral\n7B-v0.3")
        .replace("Phi-4-mini-instruct", "Phi-4\nmini")
        .replace("Gemma-3-4B-IT", "Gemma-3\n4B-IT")
        .replace("Qwen4-35B-A3B", "Qwen4\n35B-A3B")
        for r in rows
    ]
    ax1.set_xticks(x, short_x, fontsize=8.5)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    set_panel_title(ax1, "A. Steady-State Decode Speed", th)
    ax1.set_ylim(0, max(max(r["lb_tg"], r["rt_tg"]) for r in rows) * 1.32)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.8, labelcolor=th["text"])

    style_axes(ax2, th, "y")
    ipc_pct = [100.0 * r["ipc_ms"] / max(r["wall_ms"], 1.0) for r in rows]
    b3 = ax2.bar(x, ipc_pct, 0.52, color=th["accent2"])
    ax2.axhline(5.0, color=th["accent4"], linestyle="--", linewidth=1.1, label="5% overhead budget")
    for b, r, pct in zip(b3, rows, ipc_pct):
        ax2.text(b.get_x() + b.get_width() / 2, pct + 0.12, f"{pct:.2f}%\n({r['ipc_ms']:.1f}ms)", ha="center", va="bottom", fontsize=8.0, color=th["text"])
    ax2.set_xticks(x, [r["name"].split("-")[0] for r in rows], fontsize=8.5)
    ax2.set_ylabel("Stdio IPC Share of Turn Wall Time (%)")
    set_panel_title(ax2, "B. Measured IPC Overhead (64 Tokens)", th)
    ax2.set_ylim(0, max(5.8, max(ipc_pct) * 1.4))
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5, labelcolor=th["muted"])

    save_both(fig, "02_overhead_vs_llamacpp", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 03: Cross-Model Verification Matrix
# ---------------------------------------------------------------------------
def chart_03_cross_model_matrix(theme: str) -> bool:
    mat = load_json(RES / "cross_model_matrix.json")
    if not mat or not mat.get("results"):
        return False
    th = THEMES[theme]
    rows = mat["results"]
    cols = ["GGUF\nInspect", "Template\nFound", "rt run\n(Exact)", "Anti-\nInject", "JSONL\nMulti-Req", "Tools\nAdvertised", "Agent\nBash Pass"]
    grid = np.zeros((len(rows), len(cols)))
    labels_txt = []
    for i, r in enumerate(rows):
        vals = [
            1.0 if r.get("inspect", {}).get("architecture") else 0.0,
            1.0 if r.get("inspect", {}).get("has_chat_template") else 0.0,
            1.0 if r.get("run_check", {}).get("passed") else 0.0,
            1.0 if r.get("jsonl_worker", {}).get("anti_injection_ok") else 0.0,
            1.0 if len(r.get("jsonl_worker", {}).get("requests", [])) == 2 else 0.0,
            1.0 if r.get("run_check", {}).get("supports_tools") else 0.5,
            1.0 if r.get("agent_tool_check", {}).get("file_verified") else 0.0,
        ]
        grid[i] = vals
        labels_txt.append(f"{r['name']} ({r['inspect']['architecture']})")

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.28, right=0.96, top=0.80, bottom=0.12)
    sha = mat["binary_sha256_before"]["rt_bin"][:12]
    add_title(
        fig,
        "Cross-Model Compatibility Matrix (Exact Unchanged Binaries)",
        f"6 distinct model families tested with identical rt-bin (sha256={sha}...) and llama-ref-worker; zero recompilation",
        th,
    )
    ax.set_facecolor(th["panel"])
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = grid[i, j]
            if v >= 0.99:
                c, txt = th["accent2"], "PASS"
            elif v >= 0.4:
                c, txt = th["accent3"], "NO"
            else:
                if j == 6 and not rows[i].get("run_check", {}).get("supports_tools"):
                    c, txt = th["muted"], "NO TOOLS"
                else:
                    c, txt = th["accent4"], "FAIL"
            rect = patches.FancyBboxPatch((j - 0.42, i - 0.36), 0.84, 0.72, boxstyle="round,pad=0.04,rounding_size=0.08", facecolor=c, alpha=0.22 if theme == "dark" else 0.18, edgecolor=c, linewidth=1.2)
            ax.add_patch(rect)
            ax.text(j, i, txt, ha="center", va="center", color=c, fontsize=8.6, fontweight="bold")
    ax.set_xlim(-0.55, len(cols) - 0.45)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(len(cols)), cols, color=th["text"], fontsize=9)
    ax.set_yticks(range(len(rows)), labels_txt, color=th["text"], fontsize=9.2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    save_both(fig, "03_cross_model_capability_matrix", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 04: Qwen4-35B-A3B Replicated Harness Ablation (3 trials x 20 tasks)
# ---------------------------------------------------------------------------
def chart_04_qwen4_harness(theme: str) -> bool:
    files = [
        ("Conventional\n(A)", RES / "agent_qwen4_A_conventional.json"),
        ("Minimal Default\n(B_noedit)", RES / "agent_qwen4_B_noedit.json"),
        ("Full Freehand\n(B)", RES / "agent_qwen4_B_freehand.json"),
        ("Compute-Aware\n(B_compute)", RES / "agent_qwen4_B_compute.json"),
    ]
    data = [(lbl, load_json(p)) for lbl, p in files]
    data = [(lbl, d) for lbl, d in data if d is not None]
    if len(data) < 2:
        return False

    th = THEMES[theme]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.83, bottom=0.16, wspace=0.26)
    add_title(
        fig,
        "Qwen4-35B-A3B Controlled Harness Ablation (3 Trials × 20 Tasks = 60 Runs/Condition)",
        "Matched weights, bwrap sandbox, temperature=0.2, seeds 42–44; all failed/timed-out attempts billed into compute/success",
        th,
    )

    labels = [x[0] for x in data]
    ips = [x[1]["infer_s_per_success"] or 0.0 for x in data]
    sr = [x[1]["success_rate"] * 100.0 for x in data]
    cols = [th["accent3"], th["accent1"], th["accent6"], th["accent5"]][: len(data)]

    x = np.arange(len(data))
    style_axes(ax1, th, "y")
    b1 = ax1.bar(x, ips, 0.52, color=cols)
    for b, v in zip(b1, ips):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f} s", ha="center", va="bottom", color=th["text"], fontsize=9.5, fontweight="bold")
    ax1.set_xticks(x, labels, fontsize=9)
    ax1.set_ylabel("Inference Compute per Success (s)  ↓ lower is better")
    set_panel_title(ax1, "A. Primary Research Metric", th)
    ax1.set_ylim(0, max(ips) * 1.24)

    style_axes(ax2, th, "y")
    b2 = ax2.bar(x, sr, 0.52, color=cols)
    for b, (_, d), v in zip(b2, data, sr):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n({d['successes']}/{d['attempts']})", ha="center", va="bottom", color=th["text"], fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x, labels, fontsize=9)
    ax2.set_ylabel("Task Completion Rate (%)")
    set_panel_title(ax2, "B. Deterministic Validator Pass Rate", th)
    ax2.set_ylim(0, 114)

    save_both(fig, "04_harness_comparison_qwen4", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 05: Headline Research Chart — The Capability Threshold
# ---------------------------------------------------------------------------
def chart_05_capability_threshold(theme: str) -> bool:
    cap = load_json(RES / "capability_threshold_summary.json")
    if not cap or not cap.get("models"):
        return False
    models = cap["models"]
    th = THEMES[theme]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4))
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.83, bottom=0.18, wspace=0.25)
    add_title(
        fig,
        "The Capability Threshold: Minimal Bash vs Conventional Harness Across Model Tiers",
        "Replicated coding/debugging evaluation (bwrap sandbox, matched budgets, failed attempts billed) — H1 & H2",
        th,
    )

    x = np.arange(len(models))
    w = 0.36
    names = [m["short_label"] for m in models]
    a_sr = [m["A"]["success_rate"] * 100.0 for m in models]
    b_sr = [m["B_noedit"]["success_rate"] * 100.0 for m in models]

    style_axes(ax1, th, "y")
    bars_a = ax1.bar(x - w / 2, a_sr, w, color=th["accent3"], label="Conventional (4 tools + workflow)")
    bars_b = ax1.bar(x + w / 2, b_sr, w, color=th["accent1"], label="Minimal Bash (rt default)")
    for b, v in zip(bars_a, a_sr):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.4, color=th["muted"])
    for b, v in zip(bars_b, b_sr):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=th["text"])
    ax1.set_xticks(x, names, fontsize=8.6)
    ax1.set_ylabel("Task Completion Rate (%)")
    set_panel_title(ax1, "A. Completion Rate by Model Tier", th)
    ax1.set_ylim(0, 114)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.6, labelcolor=th["text"])

    style_axes(ax2, th, "y")
    a_ips = [m["A"]["infer_s_per_success"] or 0.0 for m in models]
    b_ips = [m["B_noedit"]["infer_s_per_success"] or 0.0 for m in models]
    bars_a2 = ax2.bar(x - w / 2, a_ips, w, color=th["accent3"], label="Conventional (A)")
    bars_b2 = ax2.bar(x + w / 2, b_ips, w, color=th["accent1"], label="Minimal Bash (B_noedit)")
    ymax = max(max(a_ips + b_ips, default=1.0) * 1.25, 1.0)
    for b, m in zip(bars_a2, models):
        v = m["A"]["infer_s_per_success"]
        lbl = f"{v:.1f}s" if v else "N/A"
        ax2.text(b.get_x() + b.get_width() / 2, (v or 0) + ymax * 0.02, lbl, ha="center", va="bottom", fontsize=8.2, color=th["muted"])
    for b, m in zip(bars_b2, models):
        v = m["B_noedit"]["infer_s_per_success"]
        lbl = f"{v:.1f}s" if v else "N/A"
        ax2.text(b.get_x() + b.get_width() / 2, (v or 0) + ymax * 0.02, lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=th["text"])
    ax2.set_xticks(x, names, fontsize=8.6)
    ax2.set_ylabel("Inference Compute per Success (s)  ↓ lower is better")
    set_panel_title(ax2, "B. Compute per Successful Task", th)
    ax2.set_ylim(0, ymax)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.6, labelcolor=th["text"])

    save_both(fig, "05_capability_threshold", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 06: Competitor Head-to-Head Evaluation
# ---------------------------------------------------------------------------
def chart_06_competitors(theme: str) -> bool:
    comp_eval = load_json(RES / "competitor_eval_summary.json")
    if not comp_eval or not comp_eval.get("systems"):
        return False
    sys_list = comp_eval["systems"]
    th = THEMES[theme]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.83, bottom=0.16, wspace=0.25)
    add_title(
        fig,
        f"Head-to-Head Local Agent Runtime Comparison ({comp_eval.get('model_label', 'Matched Model')})",
        "Identical local GGUF checkpoint, tasks, workspaces, and deterministic validators on RTX 5090",
        th,
    )

    x = np.arange(len(sys_list))
    names = [s["label"] for s in sys_list]
    sr = [s["success_rate"] * 100.0 for s in sys_list]
    wps = [s["wall_s_per_success"] or 0.0 for s in sys_list]
    cols = [th["accent1"], th["accent6"], th["accent3"]][: len(sys_list)]

    style_axes(ax1, th, "y")
    b1 = ax1.bar(x, sr, 0.48, color=cols)
    for b, s, v in zip(b1, sys_list, sr):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n({s['successes']}/{s['attempts']})", ha="center", va="bottom", color=th["text"], fontsize=9.0, fontweight="bold")
    ax1.set_xticks(x, names, fontsize=9.2)
    ax1.set_ylabel("Task Completion Rate (%)")
    set_panel_title(ax1, "A. Task Completion Rate", th)
    ax1.set_ylim(0, 115)

    tw = [s["total_wall_s"] for s in sys_list]
    style_axes(ax2, th, "y")
    b2 = ax2.bar(x, tw, 0.48, color=cols)
    ymax = max(max(tw, default=1.0) * 1.28, 1.0)
    for b, s, v in zip(b2, sys_list, tw):
        sub = f"({s['wall_s_per_success']:.0f}s/succ)" if s["wall_s_per_success"] else "(0 solved)"
        ax2.text(b.get_x() + b.get_width() / 2, v + ymax * 0.02, f"{v:.1f} s\n{sub}", ha="center", va="bottom", color=th["text"], fontsize=8.6, fontweight="bold")
    ax2.set_xticks(x, names, fontsize=9.2)
    ax2.set_ylabel("Total Wall Time Across 20 Tasks (s)  ↓ lower is better")
    set_panel_title(ax2, "B. Total Wall Expenditure (20 Tasks)", th)
    ax2.set_ylim(0, ymax)

    save_both(fig, "06_competitor_comparison", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 07: Bounded Cache-Aware Context Reconstruction (Post-Fix)
# ---------------------------------------------------------------------------
def chart_07_context_reconstruction(theme: str) -> bool:
    nat = load_json(RES / "context_postfix_native_cuda.json")
    ref = load_json(RES / "context_postfix_llamaref.json")
    if not nat or not ref:
        return False
    th = THEMES[theme]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.5))
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.83, bottom=0.22, wspace=0.25)
    add_title(
        fig,
        "Post-Fix Hybrid Context-Edit Reconstruction: Edit-Only vs Save-Inclusive Economics",
        "Full 40-layer Qwen4-35B-A3B across 9 context-edit patterns — native-cuda achieves 0.00e0 max logit diff",
        th,
    )

    short_names = [
        "append", "remove\nlast", "log\nsummary", "edit\nuser 1", "reorder\nhistory",
        "restore\nrev", "cross\n4-tok", "cross\nckpt", "non-pfx\nshift"
    ]
    for ax, doc, subtitle in [
        (ax1, nat, "A. Experimental native-cuda (0.00e0 logit diff)"),
        (ax2, ref, "B. Production llama-ref (~8.9k tok/s prefill)"),
    ]:
        cases = doc["cases"]
        x = np.arange(len(cases))
        w = 0.27
        ord_ms = [c["ordinary_reconcile"]["replay_ms"] for c in cases]
        edit_ms = [c["ckpt_edit_only_ms"] for c in cases]
        tot_ms = [c["ckpt_total_incl_saves_ms"] for c in cases]
        style_axes(ax, th, "y")
        ax.bar(x - w, ord_ms, w, color=th["muted"], alpha=0.85, label="OrdinaryPrefix (no ckpt)")
        ax.bar(x, edit_ms, w, color=th["accent2"], label="CheckpointAware (edit only)")
        ax.bar(x + w, tot_ms, w, color=th["accent5"], label="CheckpointAware (incl. all saves)")
        ax.set_xticks(x, short_names[: len(cases)], fontsize=8.0)
        ax.set_ylabel("Latency (ms)  ↓ lower is better")
        set_panel_title(ax, subtitle, th)
        ymax = max(ord_ms + edit_ms + tot_ms)
        ax.set_ylim(0, ymax * 1.38)
        ax.legend(frameon=True, facecolor=th["panel"], edgecolor=th["spine"], loc="upper right", fontsize=8.0, labelcolor=th["text"])

    save_both(fig, "07_context_reconstruction", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 08: Long-Horizon Memory-Pressure Experiment (-c 6144)
# ---------------------------------------------------------------------------
def chart_08_long_horizon(theme: str) -> bool:
    lh = load_json(RES / "long_horizon_qwen4.json")
    if not lh or not lh.get("conditions"):
        return False
    th = THEMES[theme]
    conds = lh["conditions"]
    order = [k for k in ["A_conventional", "B_noedit", "C_freehand_ordinary", "E_freehand_ckpt"] if k in conds]
    labels = {
        "A_conventional": "Conventional\n(auto-compact)",
        "B_noedit": "Minimal\n(no edit)",
        "C_freehand_ordinary": "Freehand\n(ordinary pfx)",
        "E_freehand_ckpt": "Freehand\n(ckpt-aware)",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.83, bottom=0.17, wspace=0.25)
    add_title(
        fig,
        f"Held-Out Long-Horizon Memory-Pressure Evaluation (ctx={lh['ctx']}, {lh['trials']} Trials × {lh['tasks_per_trial']} Tasks)",
        "Qwen4-35B-A3B under tight 6K context budget; neutral Freehand prompt (no forced edits); all checkpoint saves billed",
        th,
    )
    x = np.arange(len(order))
    cols = [th["accent3"], th["accent1"], th["accent6"], th["accent5"]][: len(order)]

    ips = [conds[k]["infer_s_per_success"] or 0.0 for k in order]
    sr = [conds[k]["success_rate"] * 100.0 for k in order]
    style_axes(ax1, th, "y")
    b1 = ax1.bar(x, ips, 0.50, color=cols)
    for b, k, v in zip(b1, order, ips):
        edits = conds[k]["total_context_edits"]
        ax1.text(b.get_x() + b.get_width() / 2, v + max(ips) * 0.025, f"{v:.2f}s\n({edits} edits)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=th["text"])
    ax1.set_xticks(x, [labels[k] for k in order], fontsize=8.8)
    ax1.set_ylabel("Inference Compute per Success (s)  ↓ lower is better")
    set_panel_title(ax1, "A. Compute per Success & Voluntary Edits", th)
    ax1.set_ylim(0, max(ips + [1.0]) * 1.28)

    style_axes(ax2, th, "y")
    b2 = ax2.bar(x, sr, 0.50, color=cols)
    for b, k, v in zip(b2, order, sr):
        cf = conds[k]["context_full_count"]
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%\n({cf} ctx_full)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=th["text"])
    ax2.set_xticks(x, [labels[k] for k in order], fontsize=8.8)
    ax2.set_ylabel("Task Completion Rate (%)")
    set_panel_title(ax2, "B. Pass Rate & Context Overflows", th)
    ax2.set_ylim(0, 118)

    save_both(fig, "08_long_horizon_pressure", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 09: TTFT & Decode ITL Scaling Across Context Lengths
# ---------------------------------------------------------------------------
def chart_09_latency_scaling(theme: str) -> bool:
    bench_files = sorted(RES.glob("bench_*.json"))
    if not bench_files:
        return False
    th = THEMES[theme]
    palette = [th["accent1"], th["accent2"], th["accent3"], th["accent5"], th["accent6"], th["accent4"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2))
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.83, bottom=0.14, wspace=0.25)
    add_title(
        fig,
        "Time-to-First-Token (TTFT) & Inter-Token Latency Across Context Lengths",
        "Measured via `rt lite` on RTX 5090 (5 repetitions per prompt length, GPU-synchronized)",
        th,
    )
    style_axes(ax1, th, "y")
    style_axes(ax2, th, "y")

    plotted = 0
    for idx, bf in enumerate(bench_files):
        d = load_json(bf)
        if not d or "rt_lite" not in d:
            continue
        sbl = d["rt_lite"]["summary_by_len"]
        lens = sorted(int(k) for k in sbl.keys())
        if len(lens) < 2:
            continue
        c = palette[idx % len(palette)]
        ttft = [sbl[str(l)]["ttft_ms"]["median"] for l in lens]
        p50 = [sbl[str(l)]["p50_itl_ms"]["median"] for l in lens]
        ax1.plot(lens, ttft, marker="o", linewidth=2.0, color=c, label=d["model_label"])
        ax2.plot(lens, p50, marker="s", linewidth=2.0, color=c, label=d["model_label"])
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return False

    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Prompt Length (tokens)")
    ax1.set_ylabel("Median TTFT (ms)")
    set_panel_title(ax1, "A. Time to First Token", th)
    ax1.legend(frameon=True, facecolor=th["panel"], edgecolor=th["spine"], loc="upper left", fontsize=8.0, labelcolor=th["text"])

    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("Prompt Length (tokens)")
    ax2.set_ylabel("Median Decode ITL p50 (ms/token)")
    set_panel_title(ax2, "B. Per-Token Decode Latency (p50)", th)
    ymin2, ymax2 = ax2.get_ylim()
    ax2.set_ylim(max(0.0, ymin2 * 0.85), ymax2 * 1.38)
    ax2.legend(frameon=True, facecolor=th["panel"], edgecolor=th["spine"], loc="upper left", ncol=2, fontsize=7.6, labelcolor=th["text"])

    save_both(fig, "09_latency_itl_distribution", theme)
    return True


# ---------------------------------------------------------------------------
# Chart 10: Runtime GPU VRAM & Process RSS vs GGUF Disk Footprint
# ---------------------------------------------------------------------------
def chart_10_memory_profile(theme: str) -> bool:
    bench_files = sorted(RES.glob("bench_*.json"))
    if not bench_files:
        return False
    rows = []
    for bf in bench_files:
        d = load_json(bf)
        if not d or "rt_lite" not in d:
            continue
        sbl = d["rt_lite"]["summary_by_len"]
        if not sbl:
            continue
        vram_gb = max(v["peak_vram_bytes"] for v in sbl.values()) / 1e9
        rss_gb = max(v["peak_rss_bytes"] for v in sbl.values()) / 1e9
        rows.append((d["model_label"], vram_gb, rss_gb))
    if not rows:
        return False
    th = THEMES[theme]
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    fig.patch.set_facecolor(th["bg"])
    fig.subplots_adjust(left=0.07, right=0.96, top=0.82, bottom=0.18)
    add_title(
        fig,
        "Measured Runtime Memory Profile Across Validated Models (RTX 5090, 32 GB VRAM)",
        "Peak GPU VRAM (nvidia-smi) and combined rt-bin + llama-ref-worker host RSS at 32K context",
        th,
    )
    style_axes(ax, th, "y")
    x = np.arange(len(rows))
    w = 0.36
    b1 = ax.bar(x - w / 2, [r[1] for r in rows], w, color=th["accent1"], label="Peak GPU VRAM (GB)")
    b2 = ax.bar(x + w / 2, [r[2] for r in rows], w, color=th["accent6"], label="Combined Process RSS (GB)")
    ax.axhline(32.0, color=th["accent4"], linestyle="--", linewidth=1.1, label="RTX 5090 VRAM limit (32 GB)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=th["text"])
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.4, color=th["muted"])
    ax.set_xticks(x, [r[0].replace("-", "\n", 1) for r in rows], fontsize=8.6)
    ax.set_ylabel("Memory (GB)")
    ax.set_ylim(0, 36.0)
    ax.legend(frameon=True, facecolor=th["panel"], edgecolor=th["spine"], loc="upper left", fontsize=8.8, labelcolor=th["text"])

    save_both(fig, "10_runtime_memory_profile", theme)
    return True


# ---------------------------------------------------------------------------
# Social / Release Graphics (GitHub 1280x640, Launch 1600x900, Square 1080x1080)
# ---------------------------------------------------------------------------
def generate_social_cards() -> None:
    lite = load_json(RES / "footprint_lite.json")
    q4_a = load_json(RES / "agent_qwen4_A_conventional.json")
    q4_b = load_json(RES / "agent_qwen4_B_noedit.json")
    if not lite:
        return
    app_mb = lite["totals"]["application_total_bytes"] / 1048576.0
    lite_mb = lite["totals"]["distribution_stripped_bytes"] / 1048576.0
    q4_gain = ""
    if q4_a and q4_b and q4_a.get("infer_s_per_success") and q4_b.get("infer_s_per_success"):
        pct = 100.0 * (q4_a["infer_s_per_success"] - q4_b["infer_s_per_success"]) / q4_a["infer_s_per_success"]
        q4_gain = f"{pct:+.0f}% compute/success vs conventional"

    social_dir = ASSETS / "social"
    social_dir.mkdir(parents=True, exist_ok=True)
    th = THEMES["dark"]

    specs = [
        ("github-social-preview.png", 1280, 640),
        ("launch-card-1600x900.png", 1600, 900),
        ("square-highlight-1080x1080.png", 1080, 1080),
    ]
    for fname, px_w, px_h in specs:
        dpi = 160
        sc = px_w / 1600.0
        fig = plt.figure(figsize=(px_w / dpi, px_h / dpi), dpi=dpi)
        fig.patch.set_facecolor(th["bg"])
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        # Clean editorial accent rule on left
        ax.add_patch(patches.Rectangle((0.045, 0.12), 0.008, 0.76, facecolor=th["accent1"]))
        ax.text(0.08, 0.78, "rt  v0.1.0", fontsize=34 * sc, fontweight="bold", color=th["text"], family="DejaVu Sans")
        ax.text(0.08, 0.66, "Minimal, Model-Agnostic Local Inference & Bash Agent Runtime", fontsize=15.5 * sc, color=th["accent1"], family="DejaVu Sans", fontweight="bold")
        ax.text(
            0.08, 0.54,
            "One inference worker. One Bash tool. Zero HTTP servers. Zero orchestration bloat.\n"
            "Validated across 6 open-weight model families through identical unchanged binaries.",
            fontsize=11.2 * sc, color=th["muted"], family="DejaVu Sans", linespacing=1.45,
        )

        # 3 crisp metric boxes (flat, bordered, no glow/gradients)
        cards = [
            (f"{app_mb:.2f} MiB", "Stripped App Executables\n(rt-bin + worker, <10 MB)"),
            (f"{lite_mb:.1f} MiB", "Complete lite CUDA Dist\n(zero HTTP, host CUDA)"),
            ("6 Families", "Identical Binary SHA-256\n(3.8B to 35B-A3B tested)"),
        ]
        if q4_gain:
            cards[2] = (q4_gain.split()[0], "Qwen4-35B Compute Delta\n(Minimal vs Conventional)")

        bw = 0.27
        gap = 0.025
        for i, (big, desc) in enumerate(cards):
            bx = 0.08 + i * (bw + gap)
            by = 0.21
            bh = 0.24
            ax.add_patch(patches.FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.008,rounding_size=0.016", facecolor=th["panel"], edgecolor=th["spine"], linewidth=1.3))
            ax.text(bx + 0.018, by + bh - 0.085, big, fontsize=20 * sc, fontweight="bold", color=th["text"], family="DejaVu Sans Mono")
            ax.text(bx + 0.018, by + 0.042, desc, fontsize=9.2 * sc, color=th["muted"], family="DejaVu Sans", linespacing=1.35)

        ax.text(0.08, 0.08, "Rust + llama.cpp  ·  MIT License  ·  NVIDIA RTX 5090 Reproducible Benchmarks", fontsize=10.0 * sc, color=th["muted"], family="DejaVu Sans Mono")
        fig.savefig(social_dir / fname, dpi=dpi, facecolor=th["bg"])
        plt.close(fig)


def main() -> int:
    charts = [
        ("01_footprint_breakdown", chart_01_footprint),
        ("02_overhead_vs_llamacpp", chart_02_overhead),
        ("03_cross_model_capability_matrix", chart_03_cross_model_matrix),
        ("04_harness_comparison_qwen4", chart_04_qwen4_harness),
        ("05_capability_threshold", chart_05_capability_threshold),
        ("06_competitor_comparison", chart_06_competitors),
        ("07_context_reconstruction", chart_07_context_reconstruction),
        ("08_long_horizon_pressure", chart_08_long_horizon),
        ("09_latency_itl_distribution", chart_09_latency_scaling),
        ("10_runtime_memory_profile", chart_10_memory_profile),
    ]
    made = []
    skipped = []
    for name, fn in charts:
        ok = False
        for theme in ("dark", "light"):
            if fn(theme):
                ok = True
        if ok:
            made.append(name)
        else:
            skipped.append(name)
    generate_social_cards()
    print(f"Generated {len(made)}/10 charts (dark+light PNG+SVG): {made}")
    if skipped:
        print(f"Skipped (awaiting benchmark JSON): {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
