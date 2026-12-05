# `rt` v0.1.0 — Social Media & Release Visual Kit

All graphics, terminal recordings, and benchmark summaries in this kit are generated directly
from verified machine-readable outputs in `results/v0.1.0/`. Every quantitative statement in
`launch-copy.md` and `technical-thread.md` is mapped to its exact source JSON file and field
path inside `benchmark-claims.json`.

## Contents

- `graphics/dark/` — 10 core benchmark charts (240 DPI PNG, dark theme)
- `graphics/light/` — 10 core benchmark charts (240 DPI PNG, light theme)
- `graphics/social/` — Release cards:
  - `github-social-preview.png` (1280 × 640)
  - `launch-card-1600x900.png` (1600 × 900)
  - `square-highlight-1080x1080.png` (1080 × 1080)
- `svg/dark/` & `svg/light/` — Vector SVG originals for all 10 charts
- `screenshots/` — Real PTY terminal captures of `rt` (`inspect`, `agent`, TUI `F5` model switch, `doctor`)
- `demo.mp4` & `demo.gif` — Real unedited PTY recording of `rt` running live local inference & Bash tool execution on RTX 5090
- `launch-copy.md` — Concise release copy for GitHub Release, Hacker News, Reddit, and X/LinkedIn
- `technical-thread.md` — Technical thread walking through architecture, footprint, capability threshold, and negative results
- `alt-text.md` — Accessible image descriptions for every chart, card, and screenshot
- `benchmark-claims.json` — Machine-readable claim-to-evidence traceability table

## Ground Rules

- Never conflate the **5.27 MiB** stripped application executables (`bin/rt-bin` + `bin/llama-ref-worker`) with the complete `lite` CUDA distribution (`96.56 MiB` unpacked / `61.73 MiB` `.tar.gz`), the `standalone` bundled-CUDA distribution (`642.76 MiB` unpacked / `453.13 MiB` `.tar.gz`), or external GGUF model weights.
- Always include negative findings alongside positive gains (e.g., short-context checkpointing overhead on fast `llama-ref` prefill, weak-model tool-calling limitations).
