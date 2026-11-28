#!/usr/bin/env python3
"""Prepare packed fixed-length TinyGPT training rows from Chinese SFT data.

Outputs raw little-endian uint16 inputs and int16 labels plus metadata JSON.
Labels are pre-shifted and supervise assistant answer tokens plus EOS only.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
USER_ID = 4
ASSIST_ID = 5
IGNORE = -100

# Deliberately downweight narrow generation/classification tasks. Firefly's
# BELLE slice already contains broad instruction data; the other categories are
# useful mainly as instruction-following auxiliary tasks.
DEFAULT_KIND_CAPS = {
    "BELLE": 260000,
    "Cot": 30000,
    "ProductDesc": 8000,
    "MRC": 25000,
    "AncientPoem": 8000,
    "OpenQA": 69843,
    "NLI": 10000,
    "Summary": 20000,
    "Couplet": 4000,
    "MusicComment": 4000,
    "NER": 8000,
    "KeywordRecognition": 4000,
    "TextCorrection": 15000,
    "SentimentAnalyze": 5000,
    "TextMatching": 5000,
    "ClassicalChinese": 10000,
    "Composition": 8000,
    "Translation": 20000,
    "JinYongGeneration": 2500,
    "LyricGeneration": 2500,
    "Dictionary": 30895,
    "StoryGeneration": 5000,
    "Program": 974,
    "ProseGeneration": 658,
}

# Observed row counts in YeungNLP/firefly-train-1.1M. They are used only to
# spread capped rows across the whole file instead of taking the first N rows
# of each task block.
KIND_TOTALS = {
    "BELLE": 543285, "Cot": 74771, "ProductDesc": 70000, "MRC": 70000,
    "AncientPoem": 69950, "OpenQA": 69843, "NLI": 50000, "Summary": 50000,
    "Couplet": 50000, "MusicComment": 50000, "NER": 50000,
    "KeywordRecognition": 50000, "TextCorrection": 50000,
    "SentimentAnalyze": 50000, "TextMatching": 50000,
    "ClassicalChinese": 50000, "Composition": 50000, "Translation": 50000,
    "JinYongGeneration": 49990, "LyricGeneration": 49985, "Dictionary": 30895,
    "StoryGeneration": 19048, "Program": 974, "ProseGeneration": 658,
}


def norm_text(s):
    return " ".join(str(s or "").replace("\x00", " ").split()) if False else str(s or "").replace("\x00", " ").strip()



TRAILING_FILLER = re.compile(
    r"(?:^|[\n。！？])(?:"
    r"如果你还有别的疑问，随时问我|"
    r"说起来，这个问题挺有意思的|"
    r"当然，具体情况还是要具体分析|"
    r"换个角度看，可能还会更清楚一些|"
    r"这是个大致的说明，细节可能需要再查证"
    r")[。！？]?\s*$"
)


def clean_assistant_text(text):
    text = norm_text(text)
    for _ in range(3):
        cleaned = TRAILING_FILLER.sub("", text).rstrip()
        if cleaned == text:
            break
        text = cleaned
    return text


def encode_messages(tok, messages, max_len):
    ids = [BOS_ID]
    mask = [0]
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = norm_text(m.get("content"))
        if role == "assistant":
            content = clean_assistant_text(content)
        if not content:
            continue
        role_id = USER_ID if role == "user" else ASSIST_ID
        content_ids = tok.encode(content, add_special_tokens=False).ids
        ids.append(role_id)
        mask.append(0)  # role tokens are forced by the runtime, not generated
        ids.extend(content_ids)
        supervise = 1 if role == "assistant" else 0
        mask.extend([supervise] * len(content_ids))
    if len(ids) < 4 or len(ids) > max_len:
        return None
    ids.append(EOS_ID)
    mask.append(1)
    if len(ids) > max_len:
        return None
    labels = [ids[i + 1] if mask[i + 1] else IGNORE for i in range(len(ids) - 1)]
    labels.append(IGNORE)
    if sum(1 for x in labels if x != IGNORE) < 3:
        return None
    return ids, labels


def encode_pair(tok, user, answer, max_len):
    user = norm_text(user)
    answer = clean_assistant_text(norm_text(answer))
    if not user or not answer or len(user) > 700 or len(answer) > 500:
        return None
    uids = tok.encode(user, add_special_tokens=False).ids
    aids = tok.encode(answer, add_special_tokens=False).ids
    if not uids or not aids:
        return None
    ids = [BOS_ID, USER_ID] + uids + [ASSIST_ID] + aids + [EOS_ID]
    if len(ids) > max_len:
        return None
    mask = [0] * len(ids)
    first_answer = 2 + len(uids) + 1
    for i in range(first_answer, len(ids)):
        mask[i] = 1
    labels = [ids[i + 1] if mask[i + 1] else IGNORE for i in range(len(ids) - 1)]
    labels.append(IGNORE)
    if sum(1 for x in labels if x != IGNORE) < 3:
        return None
    return ids, labels


class RowWriter:
    def __init__(self, outdir, seq):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.seq = seq
        self.xf = open(self.outdir / "x.u16.bin", "wb", buffering=1024 * 1024)
        self.yf = open(self.outdir / "y.i16.bin", "wb", buffering=1024 * 1024)
        self.rows = 0
        self.cur_x = []
        self.cur_y = []
        self.used_tokens = 0
        self.supervised_tokens = 0

    def add(self, ids, labels):
        if len(ids) > self.seq:
            raise ValueError("example too long")
        if len(self.cur_x) + len(ids) > self.seq:
            self.flush_row()
        self.cur_x.extend(ids)
        self.cur_y.extend(labels)
        self.used_tokens += len(ids)
        self.supervised_tokens += sum(1 for x in labels if x != IGNORE)

    def flush_row(self):
        if not self.cur_x:
            return
        n = len(self.cur_x)
        x = np.full(self.seq, PAD_ID, dtype=np.uint16)
        y = np.full(self.seq, IGNORE, dtype=np.int16)
        x[:n] = np.asarray(self.cur_x, dtype=np.uint16)
        y[:n] = np.asarray(self.cur_y, dtype=np.int16)
        x.tofile(self.xf)
        y.tofile(self.yf)
        self.rows += 1
        self.cur_x = []
        self.cur_y = []

    def close(self):
        self.flush_row()
        self.xf.close()
        self.yf.close()


def iter_original(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
                if obj.get("messages"):
                    yield obj["messages"]
            except Exception:
                continue


def iter_firefly(path, kind_caps, seed):
    caps = dict(kind_caps)
    counts = Counter()
    # Reservoir-style deterministic per-kind stride is overkill here. The file
    # is already large and approximately shuffled; a small random dropout gives
    # a stable subset without loading it into memory.
    rng = random.Random(seed)
    selected = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            kind = obj.get("kind") or "unknown"
            cap = caps.get(kind, 0)
            if cap <= 0 or counts[kind] >= cap:
                continue
            # Once close to a cap, randomly thin examples so the subset is not
            # purely the first part of a task block.
            if counts[kind] > cap * 0.8 and rng.random() < 0.35:
                continue
            counts[kind] += 1
            yield kind, obj.get("input", ""), obj.get("target", "")
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--firefly", required=True)
    ap.add_argument("--original", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--max-example-len", type=int, default=250)
    ap.add_argument("--original-repeat", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    writer = RowWriter(args.out, args.seq)
    stats = Counter()
    kind_counts = Counter()
    seen = set()

    def add_encoded(encoded, source, kind=""):
        if encoded is None:
            stats[source + "_too_long_or_bad"] += 1
            return
        ids, labels = encoded
        # The tiny hand-curated original corpus is intentionally repeated as a
        # style/behavior anchor. Firefly/Belle duplicates, on the other hand,
        # are exact noise and are removed.
        if source != "original":
            h = hashlib.blake2b(np.asarray(ids, dtype=np.uint16).tobytes(), digest_size=8).digest()
            if h in seen:
                stats[source + "_duplicate"] += 1
                return
            seen.add(h)
        writer.add(ids, labels)
        stats[source + "_examples"] += 1
        if kind:
            kind_counts[kind] += 1

    print("encoding original multi-turn corpus...", flush=True)
    original = list(iter_original(args.original))
    rng = random.Random(args.seed)
    for rep in range(args.original_repeat):
        rng.shuffle(original)
        for messages in original:
            add_encoded(encode_messages(tok, messages, args.max_example_len), "original")

    print("encoding firefly/belle corpus...", flush=True)
    # Stream through the file once. Per-kind caps make the mixture closer to a
    # general concise assistant rather than a poetry/couplet/classification model.
    counts = Counter()
    with open(args.firefly, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            try:
                obj = json.loads(line)
            except Exception:
                stats["firefly_json_error"] += 1
                continue
            kind = obj.get("kind") or "unknown"
            cap = DEFAULT_KIND_CAPS.get(kind, 0)
            if cap <= 0 or counts[kind] >= cap:
                stats["firefly_capped"] += 1
                continue
            total = KIND_TOTALS.get(kind, cap)
            accept_prob = min(1.0, (cap * 1.18) / max(1, total))
            if accept_prob < 1.0 and rng.random() > accept_prob:
                stats["firefly_sample_skipped"] += 1
                continue
            encoded = encode_pair(tok, obj.get("input", ""), obj.get("target", ""), args.max_example_len)
            if encoded is not None:
                counts[kind] += 1
                add_encoded(encoded, "firefly", kind)
            else:
                stats["firefly_too_long_or_bad"] += 1
            if line_no % 100000 == 0:
                print(f"  scanned {line_no}, rows={writer.rows}, tokens={writer.used_tokens/1e6:.1f}M", flush=True)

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
        "dtype_inputs": "<u2",
        "dtype_labels": "<i2",
        "special_ids": {"pad": PAD_ID, "bos": BOS_ID, "eos": EOS_ID, "user": USER_ID, "assistant": ASSIST_ID, "ignore": IGNORE},
    }
    with open(Path(args.out) / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
