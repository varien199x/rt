#!/usr/bin/env python3
"""
Generates a tiny, 100% architecture-valid 4-layer `qwen4exp` GGUF exercising every Qwen4-35B-A3B
subsystem (Hyper-Connections, PLE n-gram hash + dilated conv1d, 3 Gated DeltaNet layers,
1 QSA layer with 4-token block pooling + Lightning Indexer + partial RoPE, 16-expert top-4 MoE +
gated shared expert, and final HC head).

Used for rapid (<2s) differential numerical fidelity testing between pinned llama.cpp (`e86f02bc`)
and our Rust-native CUDA engine on RTX 5090, and for verifying all 12 context-edit reconstruction
invariants against fresh prefill.
"""
from __future__ import annotations

import array
import math
import random
import struct
import sys
from pathlib import Path

# GGUF types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10

GGML_TYPE_F32 = 0


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv(key: str, vtype: int, val) -> bytes:
    out = pack_str(key) + struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        out += struct.pack("<I", val)
    elif vtype == GGUF_TYPE_INT32:
        out += struct.pack("<i", val)
    elif vtype == GGUF_TYPE_UINT64:
        out += struct.pack("<Q", val)
    elif vtype == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", val)
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<B", 1 if val else 0)
    elif vtype == GGUF_TYPE_STRING:
        out += pack_str(val)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, items = val
        out += struct.pack("<IQ", elem_type, len(items))
        for it in items:
            if elem_type == GGUF_TYPE_UINT32:
                out += struct.pack("<I", it)
            elif elem_type == GGUF_TYPE_INT32:
                out += struct.pack("<i", it)
            elif elem_type == GGUF_TYPE_UINT64:
                out += struct.pack("<Q", it)
            elif elem_type == GGUF_TYPE_BOOL:
                out += struct.pack("<B", 1 if it else 0)
            elif elem_type == GGUF_TYPE_STRING:
                out += pack_str(it)
            else:
                raise ValueError(f"unsupported array elem type {elem_type}")
    return out


def align_up(n: int, align: int = 32) -> int:
    return (n + align - 1) // align * align


def make_mini_qwen4(out_path: Path, seed: int = 1337) -> None:
    rng = random.Random(seed)

    # Miniature Qwen4 dimensions preserving EVERY exact architectural invariant
    n_layer = 4
    n_embd = 256
    hc = 4
    hc_dim = hc * n_embd
    hc_lr = 64
    n_head = 4
    n_head_kv = 2
    head_dim = 256
    rope_dim = 64
    n_expert = 16
    n_expert_used = 4
    n_ff_exp = 256
    n_ff_shexp = 256
    ssm_d_conv = 4
    ssm_d_state = 128
    ssm_n_group = 4
    ssm_dt_rank = 8
    ssm_d_inner = ssm_d_state * ssm_dt_rank  # 1024
    conv_dim = 2 * ssm_d_state * ssm_n_group + ssm_d_inner  # 2048
    idx_n_head = 4
    idx_head_dim = 128
    idx_top_k = 16      # 4 blocks * 4 tokens = 16 tokens -> exercises sparse top-K as soon as seq_len > 16!
    kpool = 4
    ple_layers = [1]
    ple_ngram = 3
    ple_hpn = 4
    ple_n_heads = (ple_ngram - 1) * ple_hpn  # 8
    ple_head_dim = 32   # 8 * 32 = 256 == n_embd
    ple_conv_k = 4
    ple_vocab_each = 64
    ple_offsets = [i * ple_vocab_each for i in range(ple_n_heads)]
    ple_vocabs = [ple_vocab_each] * ple_n_heads
    ple_rows = ple_n_heads * ple_vocab_each  # 512
    ple_mults = [23703573157769, 20109073645365, 8052911324071]

    # Small valid GPT-2 byte vocab (256 single bytes + extra tokens + Qwen4 control tokens)
    # Build standard GPT-2 byte-to-unicode table
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    tokens = [b2u[i] for i in range(256)]
    token_types = [1] * 256
    specials = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<|image_pad|>",
    ]
    eos_id = 256
    im_end_id = 258
    img_id = 263
    for sp in specials:
        tokens.append(sp)
        token_types.append(3)
    while len(tokens) < 512:
        tokens.append(f"tok_{len(tokens)}")
        token_types.append(1)
    vocab_size = len(tokens)

    kvs = [
        pack_kv("general.architecture", GGUF_TYPE_STRING, "qwen4exp"),
        pack_kv("general.name", GGUF_TYPE_STRING, "Qwen4-Mini-Differential-Test"),
        pack_kv("general.alignment", GGUF_TYPE_UINT32, 32),
        pack_kv("qwen4exp.block_count", GGUF_TYPE_UINT32, n_layer),
        pack_kv("qwen4exp.context_length", GGUF_TYPE_UINT32, 1024),
        pack_kv("qwen4exp.embedding_length", GGUF_TYPE_UINT32, n_embd),
        pack_kv("qwen4exp.attention.head_count", GGUF_TYPE_UINT32, n_head),
        pack_kv("qwen4exp.attention.head_count_kv", GGUF_TYPE_UINT32, n_head_kv),
        pack_kv("qwen4exp.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        pack_kv("qwen4exp.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        pack_kv("qwen4exp.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        pack_kv("qwen4exp.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim),
        pack_kv("qwen4exp.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        pack_kv("qwen4exp.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [11, 11, 10, 0])),
        pack_kv("qwen4exp.expert_count", GGUF_TYPE_UINT32, n_expert),
        pack_kv("qwen4exp.expert_used_count", GGUF_TYPE_UINT32, n_expert_used),
        pack_kv("qwen4exp.expert_feed_forward_length", GGUF_TYPE_UINT32, n_ff_exp),
        pack_kv("qwen4exp.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, n_ff_shexp),
        pack_kv("qwen4exp.ssm.conv_kernel", GGUF_TYPE_UINT32, ssm_d_conv),
        pack_kv("qwen4exp.ssm.state_size", GGUF_TYPE_UINT32, ssm_d_state),
        pack_kv("qwen4exp.ssm.group_count", GGUF_TYPE_UINT32, ssm_n_group),
        pack_kv("qwen4exp.ssm.time_step_rank", GGUF_TYPE_UINT32, ssm_dt_rank),
        pack_kv("qwen4exp.ssm.inner_size", GGUF_TYPE_UINT32, ssm_d_inner),
        pack_kv("qwen4exp.full_attention_interval", GGUF_TYPE_UINT32, 4),
        pack_kv("qwen4exp.attention.recurrent_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, [True, True, True, False])),
        pack_kv("qwen4exp.hyper_connection.count", GGUF_TYPE_UINT32, hc),
        pack_kv("qwen4exp.hyper_connection.low_rank", GGUF_TYPE_UINT32, hc_lr),
        pack_kv("qwen4exp.attention.indexer.head_count", GGUF_TYPE_UINT32, idx_n_head),
        pack_kv("qwen4exp.attention.indexer.key_length", GGUF_TYPE_UINT32, idx_head_dim),
        pack_kv("qwen4exp.attention.indexer.top_k", GGUF_TYPE_UINT32, idx_top_k),
        pack_kv("qwen4exp.attention.compress_ratios", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, [0, 0, 0, kpool])),
        pack_kv("qwen4exp.ple.layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, ple_layers)),
        pack_kv("qwen4exp.ple.ngram_size", GGUF_TYPE_UINT32, ple_ngram),
        pack_kv("qwen4exp.ple.heads_per_ngram", GGUF_TYPE_UINT32, ple_hpn),
        pack_kv("qwen4exp.ple.conv_kernel", GGUF_TYPE_UINT32, ple_conv_k),
        pack_kv("qwen4exp.ple.eos_token_id", GGUF_TYPE_UINT32, eos_id),
        pack_kv("qwen4exp.ple.image_token_id", GGUF_TYPE_UINT32, img_id),
        pack_kv("qwen4exp.embedding_length_per_layer_input", GGUF_TYPE_UINT32, ple_head_dim),
        pack_kv("qwen4exp.ple.layer_multipliers", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT64, ple_mults)),
        pack_kv("qwen4exp.ple.head_offsets", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT64, ple_offsets)),
        pack_kv("qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT64, ple_vocabs)),
        pack_kv("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        pack_kv("tokenizer.ggml.pre", GGUF_TYPE_STRING, "qwen4"),
        pack_kv("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        pack_kv("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, token_types)),
        pack_kv("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [])),
        pack_kv("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, im_end_id),
        pack_kv("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, eos_id),
        pack_kv("tokenizer.ggml.add_bos_token", GGUF_TYPE_BOOL, False),
        pack_kv("tokenizer.ggml.add_eos_token", GGUF_TYPE_BOOL, False),
    ]

    tensors: list[tuple[str, tuple[int, ...], bytes]] = []

    def add_w(name: str, ggml_dims: tuple[int, ...], scale: float = 0.04, mean: float = 0.0):
        numel = 1
        for d in ggml_dims:
            numel *= d
        arr = array.array("f", (rng.gauss(mean, scale) for _ in range(numel)))
        if sys.byteorder != "little":
            arr.byteswap()
        tensors.append((name, ggml_dims, arr.tobytes()))

    add_w("token_embd.weight", (n_embd, vocab_size), 0.05)
    add_w("per_layer_token_embd.weight", (ple_head_dim, ple_rows), 0.05)
    add_w("output_hc_norm.weight", (n_embd, hc), 0.05, 1.0)
    add_w("output_hc_down.weight", (hc_dim, hc_lr), 0.04)
    add_w("output_hc_up.weight", (hc_lr, hc_dim), 0.04)
    add_w("output.weight", (n_embd, vocab_size), 0.04)

    for il in range(n_layer):
        add_w(f"blk.{il}.hc_attn_norm.weight", (n_embd, hc), 0.05, 1.0)
        add_w(f"blk.{il}.hc_attn_up.weight", (hc_lr, hc_dim), 0.04)
        add_w(f"blk.{il}.hc_attn_down_inject.weight", (hc_dim, hc_lr + hc), 0.04)
        add_w(f"blk.{il}.hc_ffn_norm.weight", (n_embd, hc), 0.05, 1.0)
        add_w(f"blk.{il}.hc_ffn_up.weight", (hc_lr, hc_dim), 0.04)
        add_w(f"blk.{il}.hc_ffn_down_inject.weight", (hc_dim, hc_lr + hc), 0.04)

        if il in ple_layers:
            add_w(f"blk.{il}.ple_key.weight", (n_embd, hc_dim), 0.04)
            add_w(f"blk.{il}.ple_value.weight", (n_embd, n_embd), 0.04)
            add_w(f"blk.{il}.ple_norm_key.weight", (n_embd, hc), 0.05, 1.0)
            add_w(f"blk.{il}.ple_norm_query.weight", (n_embd, hc), 0.05, 1.0)
            add_w(f"blk.{il}.ple_norm_conv.weight", (n_embd, hc), 0.05, 1.0)
            add_w(f"blk.{il}.ple_conv1d.weight", (ple_conv_k, 1, hc_dim), 0.05)

        if il < 3:
            # Gated DeltaNet
            add_w(f"blk.{il}.attn_qkv_gate.weight", (n_embd, conv_dim + ssm_d_inner), 0.04)
            add_w(f"blk.{il}.ssm_conv1d.weight", (ssm_d_conv, conv_dim), 0.05)
            add_w(f"blk.{il}.ssm_dt.bias", (ssm_dt_rank,), 0.1, -0.5)
            # ssm_a is -exp(A_log), strictly negative
            arr_a = array.array("f", (-math.exp(rng.uniform(-1.5, -0.2)) for _ in range(ssm_dt_rank)))
            if sys.byteorder != "little":
                arr_a.byteswap()
            tensors.append((f"blk.{il}.ssm_a", (ssm_dt_rank,), arr_a.tobytes()))
            add_w(f"blk.{il}.ssm_beta_alpha.weight", (n_embd, 2 * ssm_dt_rank), 0.04)
            add_w(f"blk.{il}.ssm_norm.weight", (ssm_d_state,), 0.05, 1.0)
            add_w(f"blk.{il}.ssm_out.weight", (ssm_d_inner, n_embd), 0.04)
        else:
            # Qwen Sparse Attention (QSA)
            add_w(f"blk.{il}.attn_q.weight", (n_embd, n_head * head_dim * 2), 0.04)
            add_w(f"blk.{il}.attn_k.weight", (n_embd, n_head_kv * head_dim), 0.04)
            add_w(f"blk.{il}.attn_v.weight", (n_embd, n_head_kv * head_dim), 0.04)
            add_w(f"blk.{il}.attn_output.weight", (n_head * head_dim, n_embd), 0.04)
            add_w(f"blk.{il}.attn_q_norm.weight", (head_dim,), 0.05, 1.0)
            add_w(f"blk.{il}.attn_k_norm.weight", (head_dim,), 0.05, 1.0)
            add_w(f"blk.{il}.indexer.q_proj.weight", (n_embd, idx_n_head * idx_head_dim), 0.04)
            add_w(f"blk.{il}.indexer.k_proj.weight", (n_embd, idx_head_dim), 0.04)
            add_w(f"blk.{il}.indexer.q_norm.weight", (idx_head_dim,), 0.05, 1.0)
            add_w(f"blk.{il}.indexer.k_norm.weight", (idx_head_dim,), 0.05, 1.0)

        # MoE + Shared Expert
        add_w(f"blk.{il}.ffn_gate_inp.weight", (n_embd, n_expert), 0.05)
        add_w(f"blk.{il}.ffn_gate_up_exps.weight", (n_embd, 2 * n_ff_exp, n_expert), 0.03)
        add_w(f"blk.{il}.ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), 0.03)
        add_w(f"blk.{il}.ffn_gate_inp_shexp.weight", (n_embd,), 0.05)
        add_w(f"blk.{il}.ffn_gate_shexp.weight", (n_embd, n_ff_shexp), 0.04)
        add_w(f"blk.{il}.ffn_up_shexp.weight", (n_embd, n_ff_shexp), 0.04)
        add_w(f"blk.{il}.ffn_down_shexp.weight", (n_ff_shexp, n_embd), 0.04)

    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for kv in kvs:
        header += kv

    data_offset = 0
    tensor_blobs = []
    for name, dims, raw in tensors:
        header += pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", GGML_TYPE_F32, data_offset)
        tensor_blobs.append((data_offset, raw))
        data_offset = align_up(data_offset + len(raw), 32)

    data_start = align_up(len(header), 32)
    header += b"\x00" * (data_start - len(header))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        cur = 0
        for off, raw in tensor_blobs:
            if off > cur:
                f.write(b"\x00" * (off - cur))
                cur = off
            f.write(raw)
            cur += len(raw)

    print(f"Wrote synthetic 4-layer Qwen4 GGUF: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(tensors)} tensors)")


if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/mini_qwen4exp.gguf")
    make_mini_qwen4(dest)
