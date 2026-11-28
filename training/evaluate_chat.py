#!/usr/bin/env python3
"""Greedy-decoding smoke evaluation for PDF TinyGPT checkpoints."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import TinyGPT

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
USER_ID = 4
ASSIST_ID = 5

DEFAULT_PROMPTS = [
    "你好",
    "你是谁",
    "我心情不好",
    "为什么会下雨",
    "地球为什么会有四季",
    "怎么才能睡得好",
    "什么是人工智能",
    "什么是通货膨胀",
    "黑洞是怎么形成的",
    "感冒了应该怎么办",
    "怎样开始学习 Python",
    "怎样提高英语口语",
    "苹果比橘子贵，橘子比香蕉贵，哪个最便宜",
    "如果加班我就不去，今天加班了，我去吗",
    "9乘以7等于多少",
    "写一句鼓励自己的话",
    "帮我写一条简短的请假消息",
    "把“今天天气很好”翻译成英文",
    "用 Python 怎么反转一个列表",
    "火车和飞机有什么区别",
    "为什么海水是咸的",
    "小孩子不爱吃饭怎么办",
    "给我三个保持健康的建议",
    "什么是光合作用",
    "怎样缓解工作压力",
]


@torch.no_grad()
def greedy_answer(model, tok, prompt, max_new=96, max_seq=256, device="cpu"):
    ids = [BOS_ID, USER_ID] + tok.encode(prompt, add_special_tokens=False).ids + [ASSIST_ID]
    out = []
    for _ in range(max_new):
        inp = ids[-max_seq:]
        x = torch.tensor([inp], dtype=torch.long, device=device)
        logits, _ = model(x)
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt in (EOS_ID, PAD_ID, BOS_ID, USER_ID, ASSIST_ID):
            break
        out.append(nxt)
        ids.append(nxt)
        if len(ids) >= max_seq:
            break
    return tok.decode(out, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("tokenizer")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-new", type=int, default=96)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = ck["args"]
    tok = Tokenizer.from_file(args.tokenizer)
    model = TinyGPT(
        vocab_size=int(ck["vocab_size"]),
        d_model=int(a["d_model"]), n_layers=int(a["layers"]),
        n_heads=int(a["heads"]), n_kv_heads=int(a["kv_heads"]),
        max_seq_len=int(a["seq"]), dropout=0.0, tie_weights=True,
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    prompts = DEFAULT_PROMPTS
    if args.prompts:
        prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    results = []
    for p in prompts:
        ans = greedy_answer(model, tok, p, args.max_new, int(a["seq"]), device)
        results.append({"prompt": p, "answer": ans})
        print(f"你  > {p}\nAI  > {ans}\n", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
