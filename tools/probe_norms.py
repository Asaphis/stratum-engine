#!/usr/bin/env python3
"""Measure what the norm tensors actually contain.

Gemma's RMSNorm is x * (1 + w) in the reference implementation. If this file
stores w itself, then multiplying by w alone is wrong and crushes the signal;
if the converter already folded the +1 in, w should sit near 1.0. The mean of
each norm tensor answers that directly, so this is worth measuring instead of
guessing.
"""
import struct
import sys

TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    30: ("BF16", 1, 2),
}

SIZES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class R:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        return self.f.read(n)

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        return self.read(self.u64()).decode("utf-8", "replace")

    def value(self, t):
        if t in SIZES:
            fmt = "<" + SIZES[t]
            return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u32()
            n = self.u64()
            return [self.value(et) for _ in range(n)]
        raise ValueError(f"bad value type {t}")


def main(path):
    with open(path, "rb") as f:
        r = R(f)
        magic = r.u32()
        assert magic == 0x46554747, hex(magic)
        r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        meta = {}
        for _ in range(n_kv):
            k = r.string()
            t = r.u32()
            meta[k] = r.value(t)

        tensors = {}
        order = []
        for _ in range(n_tensors):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            dt = r.u32()
            off = r.u64()
            tensors[name] = (dims, dt, off)
            order.append(name)

        align = meta.get("general.alignment", 32)
        cur = r.f.tell()
        data_start = (cur + align - 1) // align * align

        print(f"data_start={data_start} alignment={align} tensors={n_tensors}")
        print("\n-- shapes of the tensors the forward pass reads --")
        for n in ["token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                  "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight",
                  "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "output.weight"]:
            if n in tensors:
                d, dt, o = tensors[n]
                print(f"  {n:<28} dims={d} dtype={TYPES.get(dt,(dt,))[0]}")
            else:
                print(f"  {n:<28} ABSENT")

        print("\n-- norm tensor contents (is it w, or 1+w?) --")
        for n in order:
            if "norm" not in n and "layer_output_scale" not in n:
                continue
            if not (n.endswith("attn_norm.weight") or n.endswith("output_norm.weight")
                    or n.endswith("q_norm.weight") or n.endswith("k_norm.weight")
                    or n.endswith("post_attention_norm.weight") or n.endswith("ffn_norm.weight")
                    or n.endswith("post_ffw_norm.weight") or n.endswith("layer_output_scale.weight")):
                continue
            d, dt, o = tensors[n]
            if dt != 30:
                print(f"  {n:<34} dtype={TYPES.get(dt,(dt,))[0]} (skipped)")
                continue
            cnt = 1
            for x in d:
                cnt *= x
            f.seek(data_start + o)
            raw = f.read(cnt * 2)
            vals = [struct.unpack("<f", b"\x00\x00" + raw[i:i + 2])[0] for i in range(0, len(raw), 2)]
            nz = sum(1 for v in vals if v != 0)
            print(f"  {n:<34} n={cnt:<6} mean={sum(vals)/cnt:+.5f} "
                  f"min={min(vals):+.5f} max={max(vals):+.5f} nonzero={nz}")

        print("\n-- rope table --")
        if "rope_freqs.weight" in tensors:
            d, dt, o = tensors["rope_freqs.weight"]
            f.seek(data_start + o)
            cnt = 1
            for x in d:
                cnt *= x
            raw = f.read(cnt * 4)
            vals = [struct.unpack("<f", raw[i:i + 4])[0] for i in range(0, min(len(raw), 32), 4)]
            print(f"  dims={d} dtype={TYPES.get(dt,(dt,))[0]} first8={[round(v,6) for v in vals[:8]]}")

        print("\n-- first layer tensor list --")
        for n in order:
            if n.startswith("blk.0.") or n.startswith("blk.1."):
                d, dt, o = tensors[n]
                print(f"  {n:<40} {d} {TYPES.get(dt,(dt,))[0]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/home/zeus/mia/models/gemma-4-12B-it-bf16.gguf")
