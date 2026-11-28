#!/usr/bin/env python3
"""Reconstruct a floating-point TinyGPT checkpoint from a TGQ8 artifact.

This is a lossy compatibility path for continuing training when only the
quantized release artifact is available. It embeds the quantization error of
the artifact into the reconstructed fp32 weights.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch

MAGIC = b"TGQ8"
TYPE_Q8MAT = 1
TYPE_F32VEC = 2


def pad4(pos):
    return (pos + 3) & ~3


def read_tensors(blob, tokenizer_offset):
    pos = 64
    tensors = {}
    while pos < tokenizer_offset:
        pos = pad4(pos)
        if pos >= tokenizer_offset:
            break
        nlen, typ, rows, cols, dlen = struct.unpack_from("<5I", blob, pos)
        pos += 20
        name = blob[pos:pos + nlen].decode("ascii")
        pos = pad4(pos + nlen)
        data = blob[pos:pos + dlen]
        pos = pad4(pos + dlen)
        if len(data) != dlen:
            raise ValueError(f"truncated tensor {name}")
        tensors[name] = (typ, rows, cols, data)
    return tensors


def dequant_q8mat(data, rows, cols):
    nb = cols // 32
    row_width = cols + nb * 2
    arr = np.frombuffer(data, dtype=np.uint8).reshape(rows, row_width)
    q = arr[:, :cols].copy().view(np.int8).astype(np.float32)
    scales = arr[:, cols:].copy().view("<f2").reshape(rows, nb).astype(np.float32)
    return (q.reshape(rows, nb, 32) * scales[:, :, None]).reshape(rows, cols)


def convert(tgq_path, out_path):
    blob = Path(tgq_path).read_bytes()
    if blob[:4] != MAGIC:
        raise ValueError("not a TGQ8 file")
    fields = struct.unpack_from("<11I", blob, 4)
    (version, vocab_size, d_model, n_layers, n_heads, n_kv_heads,
     max_seq_len, hidden_dim, num_tensors, tokenizer_offset, tokenizer_len) = fields
    tied = struct.unpack_from("<I", blob, 4 + 44)[0]
    if version != 1:
        raise ValueError(f"unsupported TGQ version {version}")
    tensors = read_tensors(blob, tokenizer_offset)
    if len(tensors) != num_tensors:
        raise ValueError(f"header says {num_tensors} tensors, parsed {len(tensors)}")

    sd = {}
    for name, (typ, rows, cols, data) in tensors.items():
        if typ == TYPE_Q8MAT:
            arr = dequant_q8mat(data, rows, cols)
        elif typ == TYPE_F32VEC:
            arr = np.frombuffer(data, dtype="<f4").reshape(rows)
        else:
            raise ValueError(f"unknown tensor type {typ} for {name}")
        sd[name] = torch.from_numpy(arr.copy())

    if tied and "lm_head.weight" not in sd:
        sd["lm_head.weight"] = sd["tok_emb.weight"]

    args = {
        "d_model": int(d_model),
        "layers": int(n_layers),
        "heads": int(n_heads),
        "kv_heads": int(n_kv_heads),
        "seq": int(max_seq_len),
        "dropout": 0.0,
        "tokenizer": "tokenizer_pdf_v1.json",
    }
    ckpt = {
        "model": sd,
        "args": args,
        "vocab_size": int(vocab_size),
        "step": 0,
        "val_loss": None,
        "tokenizer": "tokenizer_pdf_v1.json",
        "dequantized_from_tgq": str(tgq_path),
        "hidden_dim": int(hidden_dim),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)
    print(json.dumps({
        "out": str(out_path),
        "vocab_size": vocab_size,
        "d_model": d_model,
        "layers": n_layers,
        "heads": n_heads,
        "kv_heads": n_kv_heads,
        "seq": max_seq_len,
        "hidden_dim": hidden_dim,
        "tensors": len(sd),
        "tied": bool(tied),
    }, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tgq")
    ap.add_argument("out")
    args = ap.parse_args()
    convert(args.tgq, args.out)


if __name__ == "__main__":
    main()
