#!/usr/bin/env python3
"""Filter and pack Gemma-distilled Chinese QA pairs for TinyGPT fine-tuning."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from prepare_data import RowWriter, encode_pair, norm_text


def norm_key(s):
    return re.sub(r"[\s，。！？!?,.、：:;；\"“”'‘’（）()\-—_]+", "", norm_text(s)).lower()


def mostly_cjk_or_code(s, user=""):
    # Translation and programming answers legitimately contain substantial
    # Latin text/code. For ordinary Chinese prose, filter rows that are mostly
    # unrelated Latin output.
    if re.search(r"翻译|英语|英文|Python|JavaScript|Git|SQL|Linux|API|正则", user, re.I):
        return True
    letters = sum(1 for c in s if c.isalpha() and ord(c) < 128)
    return letters <= max(25, len(s) * 0.35)


def iter_rows(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                user = norm_text(obj.get("user"))
                ans = norm_text(obj.get("assistant"))
                if user and ans:
                    yield user, ans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--curated-replay", default="")
    ap.add_argument("--alpaca-replay", default="")
    ap.add_argument("--boost-input", default="", help="JSONL rows encoded extra times after the main mixture")
    ap.add_argument("--boost-repeat", type=int, default=1)
    ap.add_argument("--alpaca-cap", type=int, default=800)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--max-example-len", type=int, default=250)
    ap.add_argument("--curated-repeat", type=int, default=2)
    ap.add_argument("--seed", type=int, default=977)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    rng = random.Random(args.seed)
    rows = []
    stats = Counter()
    seen_users = set()
    seen_pairs = set()
    bad_patterns = ["作为人工智能", "作为一个AI", "我无法回答", "抱歉，我无法", "我不是医生", "请咨询专业人士"]

    inputs = []
    for pat in args.inputs:
        matches = sorted(Path().glob(pat)) if any(c in pat for c in "*?[") else [Path(pat)]
        inputs.extend(str(x) for x in matches)
    for user, ans in iter_rows(inputs):
        stats["raw"] += 1
        user = norm_text(user)
        ans = norm_text(ans)
        if not (4 <= len(user) <= 120 and 8 <= len(ans) <= 240):
            stats["len_filtered"] += 1
            continue
        if any(x in ans for x in bad_patterns) or "http" in user or "http" in ans:
            stats["pattern_filtered"] += 1
            continue
        if not mostly_cjk_or_code(ans, user):
            stats["latin_filtered"] += 1
            continue
        uk = norm_key(user)
        pk = hashlib.blake2b((norm_key(user) + "\0" + norm_key(ans)).encode(), digest_size=10).hexdigest()
        # Exact duplicate questions usually add little in this small pilot;
        # keep the first concise answer.
        if uk in seen_users or pk in seen_pairs:
            stats["duplicate_filtered"] += 1
            continue
        seen_users.add(uk)
        seen_pairs.add(pk)
        rows.append({"user": user, "assistant": ans})
    rng.shuffle(rows)

    writer = RowWriter(args.out, args.seq)
    encoded_count = 0
    for obj in rows:
        enc = encode_pair(tok, obj["user"], obj["assistant"], args.max_example_len)
        if enc is None:
            stats["encode_filtered"] += 1
            continue
        writer.add(*enc)
        encoded_count += 1

    boost_count = 0
    if args.boost_input:
        for user, ans in iter_rows([args.boost_input]):
            enc = encode_pair(tok, user, ans, args.max_example_len)
            if enc is None:
                continue
            for _ in range(args.boost_repeat):
                writer.add(*enc)
                boost_count += 1

    replay_count = 0
    if args.curated_replay:
        replay = [json.loads(x) for x in open(args.curated_replay, encoding="utf-8") if x.strip()]
        for _ in range(args.curated_repeat):
            rng.shuffle(replay)
            for obj in replay:
                enc = encode_pair(tok, obj.get("user", ""), obj.get("assistant", ""), args.max_example_len)
                if enc is not None:
                    writer.add(*enc)
                    replay_count += 1
    alpaca_count = 0
    if args.alpaca_replay:
        data = json.load(open(args.alpaca_replay, encoding="utf-8"))
        rng.shuffle(data)
        for obj in data:
            if alpaca_count >= args.alpaca_cap:
                break
            user = (obj.get("instruction") or "").strip()
            inp = (obj.get("input") or "").strip()
            if inp:
                user = user + "\n" + inp
            output = obj.get("output", "")
            combined = user + "\n" + output
            if re.search(r"OpenAI|ChatGPT|AI助手|人工智能助手|作为一个?AI|作为人工智能", combined, re.I):
                continue
            enc = encode_pair(tok, user, output, args.max_example_len)
            if enc is not None:
                writer.add(*enc)
                alpaca_count += 1
    writer.close()
    meta = {
        "seq": args.seq,
        "rows": writer.rows,
        "used_tokens": writer.used_tokens,
        "supervised_tokens": writer.supervised_tokens,
        "fill_ratio": writer.used_tokens / max(1, writer.rows * args.seq),
        "vocab_size": tok.get_vocab_size(),
        "distill_examples": encoded_count,
        "curated_replay_examples": replay_count,
        "alpaca_replay_examples": alpaca_count,
        "boosted_examples": boost_count,
        "stats": dict(stats),
    }
    Path(args.out, "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
