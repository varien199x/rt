#!/usr/bin/env python3
"""
Emit ground-truth token IDs from the pinned official Hugging Face
`Qwen/Qwen4-35B-A3B` tokenizer.json (`849378c8db0d4537b7c6731738147378729d8920`)
for direct 100% parity verification against our Rust `Qwen4Tokenizer`.
"""
import json
import os
import sys
from pathlib import Path
from tokenizers import Tokenizer

TOK_PATH = os.environ.get(
    "QWEN4_TOKENIZER_JSON",
    str(Path.home() / "models/Qwen4-35B-A3B-tokenizer/tokenizer-compat/tokenizer.json"),
)

CORPUS = [
    "Hello, Qwen4-35B-A3B! Let's check 1234567890 and `cargo test --release`.",
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    'JSON payload: {"command": "ls -la", "timeout_s": 120} — unicode: 日本語 🚀',
    "   leading and trailing   \n\n\tspaces\r\n",
    "I'm, you're, we've, they'll, CAN'T, DON'T, it's 3.14159265358979323846.",
    "fn main() {\n    let xs: Vec<u32> = (0..1024).filter(|x| x % 3 == 0).collect();\n}\n",
    "SELECT id, count(*) FROM events WHERE ts >= '2026-12-04T00:00:00Z' GROUP BY 1;",
    "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer.json",
    "a b  c   d    e\n\n\nend",
    "Math: ∑_{i=1}^n i^2 = n(n+1)(2n+1)/6 ≈ 0.3333333",
    '#!/usr/bin/env bash\nset -euo pipefail\necho "$FREEHAND_TRANSCRIPT"\n',
]

def main() -> None:
    tok = Tokenizer.from_file(TOK_PATH)
    out = []
    for text in CORPUS:
        enc = tok.encode(text, add_special_tokens=False)
        out.append({"text": text, "ids": enc.ids})
    json.dump(out, sys.stdout)

if __name__ == "__main__":
    main()
