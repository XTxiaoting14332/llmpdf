#!/usr/bin/env python3
"""Export a PDF-compatible TinyGPT checkpoint to a compact TGQ8 blob.

The blob contains Q8 row-packed weights (block size 32, fp16 scales) plus a
compact byte-level BPE tokenizer. It is designed for a small pure-JS runtime.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

MAGIC = b"TGQ8"
VERSION = 1
TOK_MAGIC = b"TOK1"
TYPE_Q8MAT = 1
TYPE_F32VEC = 2


def pad4(buf: bytearray):
    while len(buf) & 3:
        buf.append(0)


def quantize_q8_row_split_fp16scale(w: torch.Tensor) -> bytes:
    """Quantize [M,K] matrix as row-packed [K int8][K/32 fp16 scales]."""
    arr = w.detach().cpu().numpy().astype(np.float32, copy=False)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {arr.shape}")
    rows, cols = arr.shape
    if cols % 32:
        raise ValueError(f"matrix cols={cols} is not a multiple of 32")
    nb = cols // 32
    blocks = arr.reshape(rows, nb, 32)
    amax = np.max(np.abs(blocks), axis=2)
    scale32 = np.where(amax > 0, amax / np.float32(127.0), np.float32(0)).astype(np.float32)
    scale16 = scale32.astype(np.float16)
    effective = scale16.astype(np.float32)
    inv = np.where(effective > 0, np.float32(1.0) / effective, np.float32(0)).astype(np.float32)
    q = np.clip(np.rint(blocks * inv[:, :, None]), -127, 127).astype(np.int8)
    qflat = q.reshape(rows, cols).view(np.uint8)
    sflat = scale16.astype("<f2").view(np.uint8).reshape(rows, nb * 2)
    return np.concatenate([qflat, sflat], axis=1).tobytes()


def f32_bytes(w: torch.Tensor) -> bytes:
    arr = w.detach().cpu().numpy().astype("<f4", copy=False).reshape(-1)
    return arr.tobytes()


def add_tensor(buf: bytearray, name: str, typ: int, rows: int, cols: int, data: bytes):
    encoded = name.encode("ascii")
    pad4(buf)
    buf.extend(struct.pack("<5I", len(encoded), typ, rows, cols, len(data)))
    buf.extend(encoded)
    pad4(buf)
    buf.extend(data)
    pad4(buf)


def build_tokenizer_blob(tokenizer_json: Path) -> bytes:
    tj = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    model = tj["model"]
    if model.get("type") != "BPE":
        raise ValueError("tokenizer model is not BPE")
    vocab = model["vocab"]
    vocab_size = len(vocab)
    id_to_token = [None] * vocab_size
    for token, idx in vocab.items():
        id_to_token[idx] = token
    if any(x is None for x in id_to_token):
        raise ValueError("vocab ids are not contiguous")

    merges_raw = model["merges"]
    merge_records = []
    for item in merges_raw:
        if isinstance(item, list):
            left, right = item
        else:
            left, right = item.split(" ")
        merged = left + right
        try:
            merge_records.append((vocab[left], vocab[right], vocab[merged]))
        except KeyError as exc:
            raise ValueError(f"merge references missing token: {exc}") from exc

    out = bytearray()
    out.extend(TOK_MAGIC)
    out.extend(struct.pack("<II", vocab_size, len(merge_records)))
    for token in id_to_token:
        data = token.encode("utf-8")
        if len(data) > 65535:
            raise ValueError("token too long")
        out.extend(struct.pack("<H", len(data)))
        out.extend(data)
    for left, right, merged in merge_records:
        out.extend(struct.pack("<HHHH", left, right, merged, 0))
    return bytes(out)


def export(checkpoint: Path, tokenizer_json: Path, output: Path):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck["model"]
    args = ck["args"]
    vocab_size = int(ck["vocab_size"])

    d_model = int(args["d_model"])
    n_layers = int(args["layers"])
    n_heads = int(args["heads"])
    n_kv_heads = int(args["kv_heads"])
    max_seq_len = int(args["seq"])
    head_dim = d_model // n_heads
    kv_dim = n_kv_heads * head_dim

    sample_block = sd["blocks.0.mlp.w1.weight"]
    hidden_dim = int(sample_block.shape[0])

    tensors = []
    def q8(name, source=None):
        key = source or name
        w = sd[key]
        tensors.append((name, TYPE_Q8MAT, int(w.shape[0]), int(w.shape[1]), quantize_q8_row_split_fp16scale(w)))

    def f32(name, source=None):
        key = source or name
        w = sd[key].reshape(-1)
        tensors.append((name, TYPE_F32VEC, int(w.numel()), 1, f32_bytes(w)))

    q8("tok_emb.weight")
    tied = True
    if "lm_head.weight" in sd:
        tied = bool(torch.equal(sd["lm_head.weight"], sd["tok_emb.weight"]))
    if not tied:
        q8("lm_head.weight")

    for layer in range(n_layers):
        prefix = f"blocks.{layer}."
        f32(prefix + "norm1.weight")
        q8(prefix + "attn.q_proj.weight")
        q8(prefix + "attn.k_proj.weight")
        q8(prefix + "attn.v_proj.weight")
        q8(prefix + "attn.o_proj.weight")
        f32(prefix + "norm2.weight")
        q8(prefix + "mlp.w1.weight")
        q8(prefix + "mlp.w3.weight")
        q8(prefix + "mlp.w2.weight")
    f32("norm_f.weight")

    tokenizer_blob = build_tokenizer_blob(tokenizer_json)

    body = bytearray()
    for item in tensors:
        add_tensor(body, *item)
    pad4(body)
    tokenizer_offset = 64 + len(body)
    body.extend(tokenizer_blob)
    pad4(body)

    header = bytearray()
    header.extend(MAGIC)
    header.extend(struct.pack(
        "<11I",
        VERSION,
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        max_seq_len,
        hidden_dim,
        len(tensors),
        tokenizer_offset,
        len(tokenizer_blob),
    ))
    header.extend(struct.pack("<I", 1 if tied else 0))
    while len(header) < 64:
        header.append(0)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(bytes(header + body))

    print(f"wrote {output} ({len(header + body) / 1024 / 1024:.2f} MiB)")
    print(f"config: vocab={vocab_size} d_model={d_model} layers={n_layers} heads={n_heads} kv_heads={n_kv_heads} hidden={hidden_dim} seq={max_seq_len}")
    print(f"tensors={len(tensors)} tokenizer={len(tokenizer_blob) / 1024:.1f} KiB tied_embedding={tied}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    export(args.checkpoint, args.tokenizer, args.output)


if __name__ == "__main__":
    main()
