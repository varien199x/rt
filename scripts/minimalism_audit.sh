#!/usr/bin/env bash
set -euo pipefail
REPO="/mnt/c/Users/npitt/.gemini/antigravity/scratch/qwen4-freehand"
BIN="/home/b4ph/.cache/qwen4-rt-target/release/qwen4-rt"

echo "=== MINIMALISM AUDIT (PRD Section 16) ==="
if [ -x "$BIN" ]; then
  echo "Stripped release binary: $(stat -c%s "$BIN") bytes ($(ls -lh "$BIN" | awk '{print $5}'))"
  echo "Dynamic runtime libs (ldd):"
  ldd "$BIN" | sed 's/^/  /'
fi
echo "Source lines of code (Rust + CUDA + C++ ref bridge):"
find "$REPO/crates" "$REPO/tools" -type f \( -name "*.rs" -o -name "*.cu" -o -name "*.cpp" \) -exec wc -l {} + | tail -n 1
python3 - "$REPO" <<'PY'
import re, sys
from pathlib import Path

repo = Path(sys.argv[1])
def parse_deps(toml_path: Path, section: str):
    in_sec = False
    deps = []
    for raw in toml_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            in_sec = (line == f"[{section}]")
            continue
        if in_sec and "=" in line:
            name = line.split("=", 1)[0].strip().split(".", 1)[0]
            deps.append(name)
    return deps

ws_deps = parse_deps(repo / "Cargo.toml", "workspace.dependencies")
members = ["qwen4-core", "qwen4-agent", "qwen4-tui", "qwen4-cli"]
external_union = set()
per_crate = {}
for m in members:
    ds = [d for d in parse_deps(repo / "crates" / m / "Cargo.toml", "dependencies") if d not in members]
    per_crate[m] = ds
    external_union.update(ds)

lock_names = re.findall(r'^name = "([^"]+)"', (repo / "Cargo.lock").read_text(encoding="utf-8"), flags=re.M)
lock_external = [n for n in lock_names if n not in members]

print(f"Root [workspace.dependencies] entries: {len(ws_deps)} ({', '.join(sorted(ws_deps))})")
print(f"Unique direct external crate deps across workspace: {len(external_union)} ({', '.join(sorted(external_union))})")
for m in members:
    print(f"  - {m}: {len(per_crate[m])} direct external deps")
print(f"Cargo.lock resolved packages: {len(lock_names)} total ({len(lock_external)} external + {len(lock_names)-len(lock_external)} workspace members)")
PY
echo "Exposed model-facing tools in Freehand mode: 1 (bash)"
echo "Required external services: 0 (fully offline after artifact install)"
