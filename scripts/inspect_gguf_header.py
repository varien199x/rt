#!/usr/bin/env python3
import struct, sys

p = sys.argv[1]
with open(p, "rb") as f:
    magic = f.read(4)
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    print(f"magic={magic} ver={ver} tensors_in_shard={nt} kv_count={nkv}")
    def rstr():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")
    def rval(vt):
        if vt == 0: return struct.unpack("<B", f.read(1))[0]
        if vt == 1: return struct.unpack("<b", f.read(1))[0]
        if vt == 2: return struct.unpack("<H", f.read(2))[0]
        if vt == 3: return struct.unpack("<h", f.read(2))[0]
        if vt == 4: return struct.unpack("<I", f.read(4))[0]
        if vt == 5: return struct.unpack("<i", f.read(4))[0]
        if vt == 6: return struct.unpack("<f", f.read(4))[0]
        if vt == 7: return struct.unpack("<B", f.read(1))[0] != 0
        if vt == 8: return rstr()
        if vt == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            if ln > 32:
                vals = [rval(et) for _ in range(ln)]
                return f"<array len={ln} sample={vals[:3]}>"
            return [rval(et) for _ in range(ln)]
        if vt == 10: return struct.unpack("<Q", f.read(8))[0]
        if vt == 11: return struct.unpack("<q", f.read(8))[0]
        if vt == 12: return struct.unpack("<d", f.read(8))[0]
    for _ in range(nkv):
        k = rstr()
        vt = struct.unpack("<I", f.read(4))[0]
        v = rval(vt)
        if not k.startswith("tokenizer.chat_template"):
            print(f"  KV {k} = {v}")
    for _ in range(min(nt, 60)):
        name = rstr()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        ttype, off = struct.unpack("<IQ", f.read(12))
        print(f"  TENSOR {name}: dims={dims} type={ttype}")
