#!/usr/bin/env python3
"""Prepare a smaller higher-quality fine-tune mixture."""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from prepare_data import (
    RowWriter,
    encode_messages,
    encode_pair,
    iter_original,
    KIND_TOTALS,
)

FT_KIND_CAPS = {
    "BELLE": 30000,
    "OpenQA": 15000,
    "Dictionary": 10000,
    "Cot": 8000,
    "Translation": 5000,
    "TextCorrection": 5000,
    "MRC": 5000,
    "Summary": 4000,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--firefly", required=True)
    ap.add_argument("--original", required=True)
    ap.add_argument("--alpaca", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--max-example-len", type=int, default=250)
    ap.add_argument("--original-repeat", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7331)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    writer = RowWriter(args.out, args.seq)
    rng = random.Random(args.seed)
    stats = Counter()
    kind_counts = Counter()

    def add(enc, source, kind=""):
        if enc is None:
            stats[source + "_bad_or_long"] += 1
            return
        ids, labels = enc
        writer.add(ids, labels)
        stats[source + "_examples"] += 1
        if kind:
            kind_counts[kind] += 1

    # GPT-4 Alpaca zh: concise enough examples are the main quality anchor.
    data = json.load(open(args.alpaca, encoding="utf-8"))
    rng.shuffle(data)
    for obj in data:
        user = (obj.get("instruction") or "").strip()
        inp = (obj.get("input") or "").strip()
        if inp:
            user = user + "\n" + inp
        add(encode_pair(tok, user, obj.get("output", ""), args.max_example_len), "alpaca")

    # Original hand-curated multi-turn dialogue, repeated as chat-style anchor.
    original = list(iter_original(args.original))
    for _ in range(args.original_repeat):
        rng.shuffle(original)
        for messages in original:
            add(encode_messages(tok, messages, args.max_example_len), "original")

    # A limited broad-instruction portion of Firefly reduces catastrophic
    # forgetting while keeping narrow/noisy tasks out of the fine-tune.
    counts = Counter()
    with open(args.firefly, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            kind = obj.get("kind") or ""
            cap = FT_KIND_CAPS.get(kind, 0)
            if not cap or counts[kind] >= cap:
                continue
            prob = min(1.0, cap * 1.2 / KIND_TOTALS.get(kind, cap))
            if rng.random() > prob:
                continue
            enc = encode_pair(tok, obj.get("input", ""), obj.get("target", ""), args.max_example_len)
            if enc is not None:
                counts[kind] += 1
                add(enc, "firefly", kind)

    writer.close()
    meta = {
        "seq": args.seq,
        "rows": writer.rows,
        "used_tokens": writer.used_tokens,
        "supervised_tokens": writer.supervised_tokens,
        "fill_ratio": writer.used_tokens / max(1, writer.rows * args.seq),
        "vocab_size": tok.get_vocab_size(),
        "stats": dict(stats),
        "kind_counts": dict(kind_counts),
    }
    Path(args.out, "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
