import urllib.request
import os

OUT = r"C:\Users\npitt\.gemini\antigravity\scratch\qwen4-freehand\ground_truth"
LLAMA_SHA = "e86f02bcd58974baba75cc1f404486c0c7c7a111"
FH_SHA = "a60d2bf0c0f1d26d81b2767942be0ee86b394fa9"

files = {
    "llama_qwen4exp.cpp": f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_SHA}/src/models/qwen4exp.cpp",
    "llama_delta_net_base.cpp": f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_SHA}/src/models/delta-net-base.cpp",
    "llama_qwen4exp_conv.py": f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_SHA}/conversion/qwen4exp.py",
    "llama_qwen4_template.jinja": f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_SHA}/models/templates/Qwen4-35B-A3B.jinja",
    "llama_qwen3_coder_parser.cpp": f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{LLAMA_SHA}/common/parsers/qwen3-coder.cpp",
    "freehand_prompt.md": f"https://raw.githubusercontent.com/microsoft/FreeHand/{FH_SHA}/src/freehand/prompt.md",
    "freehand_agent.py": f"https://raw.githubusercontent.com/microsoft/FreeHand/{FH_SHA}/src/freehand/runtime/agent.py",
    "freehand_meter.py": f"https://raw.githubusercontent.com/microsoft/FreeHand/{FH_SHA}/src/freehand/meter.py",
    "freehand_run.sh": f"https://raw.githubusercontent.com/microsoft/FreeHand/{FH_SHA}/src/freehand/runtime/run.sh",
}

for name, url in files.items():
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "qwen4-freehand"})
        data = urllib.request.urlopen(req, timeout=30).read()
        open(os.path.join(OUT, name), "wb").write(data)
        print(f"OK {name}: {len(data)} bytes")
    except Exception as e:
        print(f"ERR {name}: {e}")
