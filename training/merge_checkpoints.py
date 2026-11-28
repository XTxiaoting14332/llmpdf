#!/usr/bin/env python3
"""Linearly interpolate two identical-architecture TinyGPT checkpoints."""
import argparse
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("finetuned")
    ap.add_argument("out")
    ap.add_argument("--alpha", type=float, required=True, help="weight of the fine-tuned checkpoint")
    args = ap.parse_args()
    if not 0 <= args.alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    base = torch.load(args.base, map_location="cpu", weights_only=False)
    fine = torch.load(args.finetuned, map_location="cpu", weights_only=False)
    bsd = base["model"]
    fsd = fine["model"]
    if set(bsd) != set(fsd):
        raise ValueError(f"state keys differ: base-only={sorted(set(bsd)-set(fsd))[:5]} fine-only={sorted(set(fsd)-set(bsd))[:5]}")
    out = {}
    a = args.alpha
    for key in fsd:
        if bsd[key].shape != fsd[key].shape:
            raise ValueError(f"shape mismatch for {key}: {bsd[key].shape} vs {fsd[key].shape}")
        out[key] = bsd[key].mul(1.0 - a).add(fine["model"][key], alpha=a)
    if "tok_emb.weight" in out and "lm_head.weight" in out:
        tied = out["tok_emb.weight"]
        out["lm_head.weight"] = tied
    ck = dict(fine)
    ck["model"] = out
    ck["merge"] = {"base": args.base, "finetuned": args.finetuned, "alpha": a}
    torch.save(ck, args.out)
    print(f"wrote {args.out} alpha={a}")


if __name__ == "__main__":
    main()
