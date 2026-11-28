#!/usr/bin/env python3
"""Print side-by-side before/after answers from eval_tgq/evaluate_chat JSON files."""
import argparse
import json


def load(path):
    return {x["prompt"]: x.get("answer", "") for x in json.load(open(path, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    before = load(args.before)
    after = load(args.after)
    lines = []
    for prompt in before:
        b = before.get(prompt, "")
        a = after.get(prompt, "")
        changed = "CHANGED" if a != b else "same"
        lines.append(f"## {prompt} [{changed}]\n\nBEFORE: {b}\n\nAFTER: {a}\n")
    text = "\n".join(lines)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
