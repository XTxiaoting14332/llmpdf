#!/usr/bin/env python3
"""Prepare priority encyclopedia-focused fine-tune rows (v2)."""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from prepare_data import RowWriter, encode_messages, encode_pair, iter_original, KIND_TOTALS

WIKI_UNIQUE_CAP = 20000
ALPACA_CAP = 25000
FT_KIND_CAPS = {
    "BELLE": 5000,
    "OpenQA": 5000,
    "Dictionary": 3000,
    "Cot": 3000,
    "Translation": 2000,
    "TextCorrection": 2000,
}
PROMPTS = [
    "什么是{}？",
    "{}是什么？",
    "请介绍一下{}。",
    "简单解释一下{}。",
    "{}是什么意思？",
]


def clean_title(title):
    title = (title or "").strip()
    title = re.sub(r"\s+", "", title)
    return title


def clean_para(text):
    text = re.sub(r"\[\d+\]", "", text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def lead_paragraphs(title, text, max_chars=340):
    lead = (text or "").split("\n##", 1)[0]
    paras = [clean_para(p) for p in re.split(r"\n\s*\n", lead)]
    paras = [p for p in paras if p and p != title]
    if not paras:
        return ""
    out = paras[0]
    # Remove long parenthetical romanization/English glosses; they tend to be
    # hallucinated back as fake translations by a very small model.
    out = re.sub(r"（[^）]*[A-Za-z][^）]*）", "", out)
    out = re.sub(r"\([^)]*[A-Za-z][^)]*\)", "", out)
    # Keep the first one or two complete sentences where possible. Concise
    # encyclopedia answers are easier for a 15M model to memorize and mimic.
    parts = [p for p in re.split(r"(?<=[。！？；])", out) if p]
    if parts:
        short = parts[0]
        if len(short) < 140 and len(parts) > 1:
            short += parts[1]
        if len(short) >= 60:
            out = short
    out = re.sub(r"\s+", " ", out).strip()
    return out[:max_chars].strip()


FORMATION_PROMPTS = {
    "黑洞": "{}是怎么形成的？",
    "雨": "为什么会下{}？",
    "降水": "{}是怎么形成的？",
    "云": "{}是怎么形成的？",
    "雪": "{}是怎么形成的？",
    "地震": "{}是怎么形成的？",
    "台风": "{}是怎么形成的？",
}
CAUSE_PROMPTS = {
    "通货膨胀": "为什么会发生{}？",
    "季节": "地球为什么会有四季？",
    "海水": "为什么海水是咸的？",
    "光合作用": "{}的过程是什么？",
    "睡眠": "为什么人需要{}？",
}
CORE_TITLES = {
    "黑洞", "通货膨胀", "光合作用", "雨", "降水", "季节", "海水", "睡眠",
    "人工智能", "Python", "数学", "物理", "化学", "生物学", "地球", "太阳",
    "感冒", "普通感冒", "飞机", "火车", "儿童", "工作", "压力",
}


def wiki_prompts(title, rng):
    prompts = [rng.choice(PROMPTS).format(title)]
    if title in FORMATION_PROMPTS:
        prompts.append(FORMATION_PROMPTS[title].format(title))
    elif title in CAUSE_PROMPTS:
        prompts.append(CAUSE_PROMPTS[title].format(title))
    elif title in CORE_TITLES:
        prompts.append(rng.choice(PROMPTS).format(title))
    return prompts


THEMATIC_HEADINGS = {
    "黑洞": ("形成", "演化", "产生"),
    "雨": ("形成", "成因", "过程", "降水"),
    "降水": ("形成", "成因", "过程"),
    "云": ("形成", "成因", "过程"),
    "雪": ("形成", "成因", "过程"),
    "地震": ("成因", "形成", "发生"),
    "台风": ("形成", "成因", "生成"),
    "通货膨胀": ("成因", "原因", "理论"),
    "季节": ("成因", "形成", "原因"),
    "海水": ("盐", "成分", "成因"),
    "光合作用": ("过程", "原理", "机制"),
    "睡眠": ("作用", "功能", "原因"),
}


def clean_answer_text(text, max_chars=340):
    out = clean_para(text)
    out = re.sub(r"（[^）]*[A-Za-z][^）]*）", "", out)
    out = re.sub(r"\([^)]*[A-Za-z][^)]*\)", "", out)
    parts = [p for p in re.split(r"(?<=[。！？；])", out) if p]
    if parts:
        short = parts[0]
        if len(short) < 140 and len(parts) > 1:
            short += parts[1]
        if len(short) >= 50:
            out = short
    return re.sub(r"\s+", " ", out).strip()[:max_chars].strip()


def thematic_answer(title, full_text, fallback, max_chars=340):
    """Extract a matching formation/cause/process section when available."""
    headings = THEMATIC_HEADINGS.get(title, ())
    if not headings:
        return fallback
    text = full_text or ""
    matches = list(re.finditer(r"\n##\s*([^\n]+)\n", text))
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        if not any(key in heading for key in headings):
            continue
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end]
        paras = [clean_answer_text(p, max_chars) for p in re.split(r"\n\s*\n", body)]
        paras = [p for p in paras if len(p) >= 50]
        if paras:
            return paras[0]
    return ""


def wiki_qa_pairs(title, answer, full_text, rng):
    pairs = [(rng.choice(PROMPTS).format(title), answer)]
    if title in FORMATION_PROMPTS or title in CAUSE_PROMPTS:
        special_answer = thematic_answer(title, full_text, answer)
        if special_answer:
            if title in FORMATION_PROMPTS:
                pairs.append((FORMATION_PROMPTS[title].format(title), special_answer))
            else:
                pairs.append((CAUSE_PROMPTS[title].format(title), special_answer))
    elif title in CORE_TITLES:
        pairs.append((rng.choice(PROMPTS).format(title), answer))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--wiki", required=True)
    ap.add_argument("--firefly", required=True)
    ap.add_argument("--original", required=True)
    ap.add_argument("--alpaca", required=True)
    ap.add_argument("--curated", default="")
    ap.add_argument("--sharegpt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--max-example-len", type=int, default=250)
    ap.add_argument("--seed", type=int, default=9021)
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

    if args.curated:
        print("encoding curated core QA...", flush=True)
        curated = []
        with open(args.curated, encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if obj.get("user") and obj.get("assistant"):
                    curated.append(obj)
        # Repeat small curated facts in different positions. They are general
        # high-frequency QA patterns and counteract noisy instruction data.
        for _ in range(20):
            rng.shuffle(curated)
            for obj in curated:
                add(encode_pair(tok, obj["user"], obj["assistant"], args.max_example_len), "curated")

    if args.sharegpt:
        print("encoding ShareGPT replay...", flush=True)
        share_count = 0
        with open(args.sharegpt, encoding="utf-8") as f:
            for line in f:
                if share_count >= 10000:
                    break
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                conv = obj.get("conversations") or []
                messages = []
                for item in conv:
                    role = item.get("from")
                    if role in ("human", "user"):
                        role = "user"
                    elif role in ("gpt", "assistant"):
                        role = "assistant"
                    else:
                        continue
                    messages.append({"role": role, "content": item.get("value", "")})
                enc = encode_messages(tok, messages, args.max_example_len)
                if enc is not None:
                    share_count += 1
                    add(enc, "sharegpt")

    print("encoding priority wiki lead QA...", flush=True)
    wiki_unique = 0
    wiki_examples = 0
    pf = pq.ParquetFile(args.wiki)
    # The shard is ordered approximately by Wikipedia importance/article id.
    # Prioritize early broad/core articles instead of randomly sampling many
    # long-tail entries that a 15M model cannot memorize anyway.
    for batch in pf.iter_batches(batch_size=1000, columns=["title", "text"]):
        rows = batch.to_pylist()
        # Shuffle only inside each batch so close neighbors do not always pack
        # together, while preserving the global priority order.
        rng.shuffle(rows)
        for row in rows:
            if wiki_unique >= WIKI_UNIQUE_CAP:
                break
            title = clean_title(row.get("title"))
            if not title or len(title) > 40:
                continue
            answer = lead_paragraphs(title, row.get("text", ""))
            if len(answer) < 60:
                continue
            added = False
            for prompt, qa_answer in wiki_qa_pairs(title, answer, row.get("text", ""), rng):
                enc = encode_pair(tok, prompt, qa_answer, args.max_example_len)
                if enc is not None:
                    wiki_examples += 1
                    add(enc, "wiki")
                    added = True
            if added:
                wiki_unique += 1
        if wiki_unique >= WIKI_UNIQUE_CAP:
            break
        if writer.rows % 10000 < 1000:
            print(f"  wiki_unique={wiki_unique} wiki_examples={wiki_examples} rows={writer.rows}", flush=True)

    print("encoding alpaca replay...", flush=True)
    alpaca = json.load(open(args.alpaca, encoding="utf-8"))
    rng.shuffle(alpaca)
    alpaca_count = 0
    for obj in alpaca:
        if alpaca_count >= ALPACA_CAP:
            break
        user = (obj.get("instruction") or "").strip()
        inp = (obj.get("input") or "").strip()
        if inp:
            user += "\n" + inp
        enc = encode_pair(tok, user, obj.get("output", ""), args.max_example_len)
        if enc is not None:
            alpaca_count += 1
            add(enc, "alpaca")

    print("encoding original dialogue replay...", flush=True)
    original = list(iter_original(args.original))
    rng.shuffle(original)
    for messages in original:
        add(encode_messages(tok, messages, args.max_example_len), "original")

    print("encoding broad instruction replay...", flush=True)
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
        "wiki_unique": wiki_unique,
        "wiki_prompt_examples": wiki_examples,
    }
    Path(args.out, "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
