#!/usr/bin/env python3
"""Train a full-byte-coverage 6374-token BPE tokenizer for the TinyGPT PDF model."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<|user|>", "<|assistant|>"]


def iter_training_text(firefly_path, original_path, stride=4, max_chars=1200):
    # Original high-quality dialogue first, repeated lightly so everyday chat
    # punctuation and phrasing are represented despite its small size.
    for _ in range(3):
        with open(original_path, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                for m in obj.get("messages", []):
                    text = (m.get("content") or "").strip()
                    if text:
                        yield text[:max_chars]

    # Every Nth row covers all Firefly task types without loading the 1.1GB
    # file. Inputs are included because prompts need compact tokenization too.
    with open(firefly_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % stride:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            for key in ("input", "target"):
                text = (obj.get(key) or "").strip()
                if text:
                    yield text[:max_chars]

    # Small seed of common ASCII/technical words. The byte alphabet guarantees
    # coverage regardless; these strings merely give frequent Latin words a
    # chance to merge into efficient tokens.
    ascii_seed = """
AI ChatGPT Python JavaScript PDF HTML CSS JSON API CPU GPU CUDA Linux Windows macOS
hello world yes no okay thanks thank you please sorry error token model transformer
machine learning deep learning neural network artificial intelligence open source
the quick brown fox jumps over the lazy dog 0123456789abcdefghijklmnopqrstuvwxyz
ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
"""
    for _ in range(100):
        yield ascii_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--firefly", required=True)
    ap.add_argument("--original", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab-size", type=int, default=6374)
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=True)
    tok.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(iter_training_text(args.firefly, args.original, args.stride), trainer=trainer)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))

    ids = {s: tok.token_to_id(s) for s in SPECIALS}
    print("special_ids", ids)
    print("vocab_size", tok.get_vocab_size())
    if ids != {s: i for i, s in enumerate(SPECIALS)}:
        raise RuntimeError("special token ids are not in required positions")
    for text in ["你好", "为什么会下雨", "人工智能是计算机科学的一个分支。", "hello Python AI world"]:
        enc = tok.encode(text, add_special_tokens=False)
        print(text, len(enc.ids), enc.tokens[:20], enc.ids[:20])
    if tok.encode("Q", add_special_tokens=False).ids == [3]:
        raise RuntimeError("ASCII byte coverage check failed")


if __name__ == "__main__":
    main()
