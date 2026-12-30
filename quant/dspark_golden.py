#!/usr/bin/env python3
"""What a pack of dspark_pack.py guesses, in numpy: golden.safetensors for `gpumodel::dspark::tests::golden` (docs/development.md).

  dspark_golden.py PACK GGUF ROWS OUT [--act fp4|int8|fp8|none]

PACK  a directory written by dspark_pack.py
GGUF  the model's first shard, for its embeddings (token_embd.weight, F16)
ROWS  a safetensors file of what the model read: `feats` BF16 [n][15360], the inputs of layers 37-39 (the mean of the four
      streams) at n >= 160 positions in a row, and `tokens` I32 [n + 1], the tokens there and the one after
OUT   the file to write: the first 128 rows are the window, then three guesses after each of the next 32
--act how activations are rounded before a product: two MXFP4 columns (default; compute capability 12.0), 8-bit integers (other
      GPUs), FP8 as the model was trained, or not at all
"""

import argparse
import json
import mmap
import struct
from pathlib import Path

import numpy as np

from dspark_pack import E2M1, PAIRS, round_bf16, save

HD, HEADS, RD, Q, WINDOW, ROWS, T = 512, 64, 64, 1280, 128, 32, 3


def load(path):
    b = np.memmap(path, "u1", "r")
    n = int(b[:8].view("<u8")[0])
    kinds = {"U8": "u1", "BF16": "<u2", "F32": "<f4", "I32": "<i4"}
    return {k: b[8 + n + t["data_offsets"][0] : 8 + n + t["data_offsets"][1]].view(kinds[t["dtype"]]).reshape(t["shape"]) for k, t in json.loads(bytes(b[8 : 8 + n])).items() if k != "__metadata__"}


def embeddings(path):
    """token_embd.weight of a GGUF file"""
    f = open(path, "rb")
    m, at = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), 8

    def u(t):
        nonlocal at
        at += struct.calcsize("<" + t)
        return struct.unpack_from("<" + t, m, at - struct.calcsize("<" + t))[0]

    def text():
        nonlocal at
        n = u("Q")
        at += n
        return m[at - n : at].decode("utf-8", "replace")

    def value(t):
        if t == 8:
            return text()
        if t == 9:
            e, n = u("I"), u("Q")
            return [value(e) for _ in range(n)]
        return u({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])

    tensors, keys = u("Q"), u("Q")
    meta = {}
    for _ in range(keys):
        k = text()
        meta[k] = value(u("I"))
    where = {}
    for _ in range(tensors):
        name = text()
        dims = [u("Q") for _ in range(u("I"))]
        where[name] = (dims, u("I"), u("Q"))
    align = meta.get("general.alignment", 32)
    (d, n), kind, off = where["token_embd.weight"]
    assert kind == 1, "embeddings that are not F16"
    return np.frombuffer(m, "<f2", offset=-(-at // align) * align + off, count=d * n).reshape(n, d)


def bf(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def f32(x):
    return x.astype(np.float32)


def blocks(x):
    y = x.reshape(-1, 32)
    return y, np.maximum(np.abs(y).max(-1, keepdims=True), 1e-30)


def fp4(x):
    y, top = blocks(x)
    s = np.exp2(np.ceil(np.log2(top / 6)))
    return (E2M1[np.searchsorted((E2M1[1:] + E2M1[:-1]) / 2, np.abs(y) / s)] * np.sign(y) * s).reshape(x.shape)


def fp8(x):
    y, top = blocks(x)
    s = np.exp2(np.ceil(np.log2(np.maximum(top, 1e-4) / 448)))
    v = np.abs(y) / s
    step = np.exp2(np.floor(np.log2(np.maximum(v, 2.0**-6))) - 3)
    return (np.sign(y) * np.minimum(np.rint(v / step) * step, 448) * s).reshape(x.shape)


def int8(x):
    y, top = blocks(x)
    return (np.rint(y * (119 / top)) * (top / 119)).reshape(x.shape)


ACTS = {"none": lambda x: x, "fp8": fp8, "int8": int8, "fp4": lambda x: (lambda a: a + fp4(x - a))(fp4(x))}


def nibbles(t, n):
    q, s = t[n + ".q"], t[n + ".s"]
    c = np.stack([q & 15, q >> 4], -1).reshape(len(q), -1)
    return f32(E2M1[c & 7] * np.where(c >> 3, -1, 1)) * np.exp2(f32(s) - 127).repeat(32, 1)


def two_bit(q, s):
    b = np.stack([q & 15, q >> 4], -1).reshape(len(q), -1, 4, 8)  # words of eight nibbles
    hi, neg = np.stack([b & 1, b >> 1 & 1], 2), np.stack([b >> 3, b >> 2 & 1], 2)
    lo, up = (np.array(p, np.float32)[s >> 6][..., None] for p in zip(*PAIRS))
    shape = (len(q), -1, 32)
    v = np.where(hi.reshape(shape) == 1, up, lo) * np.where(neg.reshape(shape) == 1, -1, 1)
    return f32(v * np.exp2(f32(s & 63) + 64 - 127)[..., None]).reshape(len(q), -1)


def norm(x, w):
    return round_bf16(f32(x / np.sqrt(np.square(x, dtype=np.float64).mean(-1, keepdims=True) + 1e-20) * w))


def rope(x, pos, back=False):
    a = np.asarray(pos, np.float32)[..., None] * 10000.0 ** (-np.arange(0, RD, 2, dtype=np.float32) / RD)
    c, s = np.cos(a), np.sin(a) * (-1 if back else 1)
    y, p, q = x.copy(), x[..., -RD::2], x[..., 1 - RD :: 2]
    y[..., -RD::2], y[..., 1 - RD :: 2] = p * c - q * s, p * s + q * c
    return y


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def mixes(h, fn, scale, base):
    """h [t][4][d]: the weights of the streams in a sublayer's input, of its output in each, and between them"""
    x = h.reshape(len(h), -1)
    m = x @ fn.reshape(24, -1).T / np.sqrt(np.square(x, dtype=np.float64).mean(-1, keepdims=True) + 1e-20)
    e = 1e-6
    pre, post = sigmoid(m[:, :4] * scale[0] + base[:4]) + e, 2 * sigmoid(m[:, 4:8] * scale[1] + base[4:8])
    c = (m[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4)
    c = np.exp(c - c.max(-1, keepdims=True))
    c = c / c.sum(-1, keepdims=True) + e
    c = c / (c.sum(-2, keepdims=True) + e)
    for _ in range(19):
        c = c / (c.sum(-1, keepdims=True) + e)
        c = c / (c.sum(-2, keepdims=True) + e)
    return pre, post, c


def mix_in(h, m):
    return round_bf16(f32(np.einsum("ts,tsd->td", m, h)))


def mix_out(x, h, post, c):
    return round_bf16(f32(post[:, :, None] * x[:, None] + np.einsum("tjk,tjd->tkd", c, h)))


class Drafter:
    def __init__(self, path, act):
        path = Path(path)
        self.cfg = json.load(open(path / "config.json"))
        self.t, self.act, self.w = load(path / "drafter.safetensors"), ACTS[act], {}
        self.stages = range(len(self.cfg["experts"]))

    def lin(self, name, x):
        if name not in self.w:
            self.w[name] = nibbles(self.t, name)
        return self.act(x) @ self.w[name].T

    def expert(self, z, n, slot):
        key = (z, n, slot)
        if key not in self.w:
            self.w[key] = two_bit(self.t[f"{z}.{n}.q"][slot], self.t[f"{z}.{n}.s"][slot])
        return self.w[key].T

    def context(self, feats):
        """each stage's keys and values of the rows, from position 0 on"""
        kv = self.lin("ctx_kv", norm(self.lin("main_proj", feats), self.t["main_norm"]))
        return [fp8(rope(norm(kv[:, z * HD : (z + 1) * HD], self.t[f"{z}.kv_norm"]), np.arange(len(kv)))) for z in self.stages]

    def glu(self, gu, weight=1.0):
        g, u = np.split(gu, 2, -1)
        lim = self.cfg["swiglu_limit"]
        g = np.minimum(g, lim)
        return round_bf16(f32(g * sigmoid(g) * np.clip(u, -lim, lim) * weight))

    def moe(self, z, x):
        y = self.lin(f"{z}.sh_dn", self.glu(self.lin(f"{z}.sh_gu", x)))
        score = np.sqrt(np.logaddexp(0, x @ bf(self.t[f"{z}.gate"]).T))
        have = self.cfg["experts"][z]
        a = self.act(x)
        for r in range(len(x)):
            slots = np.argsort(-(score[r] + self.t[f"{z}.bias"])[have], kind="stable")[:3]
            w = score[r][have][slots]
            for s, v in zip(slots, w / w.sum() * self.cfg["route_scale"]):
                y[r] += self.act(self.glu(a[r : r + 1] @ self.expert(z, "gu", s), v))[0] @ self.expert(z, "dn", s)
        return y

    def draft(self, ctx, pos, embed, noise, tok):
        """guesses after the token `tok` at position `pos`, the rows of `ctx` before it known"""
        t, at = self.t, pos + np.arange(T)
        h = np.stack([embed] + [noise] * (T - 1))[:, None].repeat(4, 1)
        pre = np.tile(np.float32([1, 0, 0, 0]), (T, 1))
        for z in self.stages:
            hc = lambda k: [t[f"{z}.hc_{k}_{p}"].reshape(-1) if p == "fn" else t[f"{z}.hc_{k}_{p}"] for p in ("fn", "scale", "base")]
            after, post, c = mixes(h, *hc("attn"))
            qkv = self.lin(f"{z}.qkv", norm(mix_in(h, pre), t[f"{z}.attn_norm"]))
            q = rope(self.lin(f"{z}.wq_b", norm(qkv[:, :Q], t[f"{z}.q_norm"])).reshape(T, HEADS, HD), at[:, None])
            kv = np.concatenate([ctx[z][max(pos - WINDOW, 0) : pos], fp8(rope(norm(qkv[:, Q:], t[f"{z}.kv_norm"]), at))])
            a = np.concatenate([q @ kv.T / HD**0.5, np.tile(t[f"{z}.sink"].reshape(1, HEADS, 1), (T, 1, 1))], -1)
            a = np.exp(a - a.max(-1, keepdims=True))
            o = rope(round_bf16(f32((a / a.sum(-1, keepdims=True))[..., :-1] @ kv)), at[:, None], True).reshape(T, 8, -1)
            if f"{z}.wo_a" not in self.w:
                self.w[f"{z}.wo_a"] = nibbles(t, f"{z}.wo_a")
            o = np.einsum("tgi,gri->tgr", self.act(o), self.w[f"{z}.wo_a"].reshape(8, 1024, -1), optimize=True).reshape(T, -1)
            h = mix_out(self.lin(f"{z}.wo_b", round_bf16(f32(o))), h, post, c)
            pre, post, c = mixes(h, *hc("ffn"))
            h = mix_out(self.moe(z, norm(mix_in(h, after), t[f"{z}.ffn_norm"])), h, post, c)
        y = self.lin("head", norm(mix_in(h, pre), t["norm"]))
        ids, p = [], []
        for j in range(T):
            v = y[j] + bf(t["markov_head"]) @ bf(t["markov_embed"][tok])
            v = np.exp(v - v.max())
            k = int(v.argmax())
            tok = int(t["ids"][k])
            ids.append(tok)
            p.append(1 / v.sum())
        return ids, p


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("pack", "gguf", "rows", "out"):
        a.add_argument(n)
    a.add_argument("--act", choices=ACTS, default="fp4")
    a = a.parse_args()
    d, embed, rows = Drafter(a.pack, a.act), embeddings(a.gguf), load(a.rows)
    feats, tokens = rows["feats"][: WINDOW + ROWS], rows["tokens"][: WINDOW + ROWS + 1]
    assert len(feats) == WINDOW + ROWS and len(tokens) == WINDOW + ROWS + 1, "too few rows"
    noise = f32(embed[d.cfg["noise"]])
    ctx = d.context(bf(feats))
    got = []
    for r in range(ROWS):
        tok = int(tokens[WINDOW + r + 1])
        got.append(d.draft([k[: WINDOW + r + 1] for k in ctx], WINDOW + r + 1, f32(embed[tok]), noise, tok))
        print(tok, *got[-1], flush=True)
    tok = tokens[WINDOW + 1 :].astype(np.int32)
    kv0 = (round_bf16(f32(ctx[0][WINDOW:])).view(np.uint32) >> 16).astype(np.uint16)
    save(a.out, dict(feats=feats, tok=tok, embed=f32(embed[tok]), noise=noise, ids3=np.int32([g[0] for g in got]), p3=np.float32([g[1] for g in got]), kv0=kv0))


if __name__ == "__main__":
    main()
