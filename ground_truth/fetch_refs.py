import urllib.request
import json
import os

OUT = r"C:\Users\npitt\.gemini\antigravity\scratch\qwen4-freehand\ground_truth"
os.makedirs(OUT, exist_ok=True)

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4-freehand"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()

# 1. Exact GGUF file tree with LFS sha256
tree = json.loads(fetch("https://huggingface.co/api/models/ggml-org/Qwen4-35B-A3B-GGUF/tree/06c1bf24df22f0045948928730f4ac8169a81f30").decode("utf-8"))
open(os.path.join(OUT, "gguf_tree.json"), "w", encoding="utf-8").write(json.dumps(tree, indent=2))
print("=== GGUF LFS Manifest (rev 06c1bf24) ===")
for item in tree:
    if item["path"].endswith(".gguf"):
        oid = (item.get("lfs") or {}).get("oid", "")
        print(f"  {item['path']:52s} {item['size']:13d}  sha256={oid}")

# 2. llama.cpp PR #33626 files
pr_files = json.loads(fetch("https://api.github.com/repos/ggml-org/llama.cpp/pulls/33626/files?per_page=100").decode("utf-8"))
open(os.path.join(OUT, "pr_33626_files.json"), "w", encoding="utf-8").write(json.dumps(pr_files, indent=2))
print("\n=== llama.cpp PR #33626 ===")
for f in pr_files:
    print(f"  {f['filename']} (+{f['additions']}/-{f['deletions']})")

# 3. FreeHand repo file list
fh_tree = json.loads(fetch("https://api.github.com/repos/microsoft/FreeHand/git/trees/a60d2bf0c0f1d26d81b2767942be0ee86b394fa9?recursive=1").decode("utf-8"))
open(os.path.join(OUT, "freehand_tree.json"), "w", encoding="utf-8").write(json.dumps(fh_tree, indent=2))
print("\n=== FreeHand src/ files ===")
for t in fh_tree.get("tree", []):
    if t["path"].startswith("src/") and t["type"] == "blob":
        print(" ", t["path"])
