#!/usr/bin/env python3
"""GPU trainer for the PDF-compatible TinyGPT architecture."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model import TinyGPT

IGNORE = -100


def lr_at(step, total, warmup, base_lr, min_lr):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * prog))


def save_model(model, args_obj, vocab_size, step, val_loss, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    state_dict = model.state_dict()
    torch.save({
        "model": {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v.detach().cpu() for k, v in state_dict.items()},
        "args": vars(args_obj) if hasattr(args_obj, "__dict__") else dict(args_obj),
        "vocab_size": vocab_size,
        "step": step,
        "val_loss": val_loss,
        "tokenizer": getattr(args_obj, "tokenizer", "tokenizer_v5.json"),
    }, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--min-lr", type=float, default=2.5e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-rows", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = json.loads((Path(args.data) / "meta.json").read_text())
    rows = int(meta["rows"])
    seq = int(meta["seq"])
    if seq != args.seq:
        raise ValueError(f"data seq={seq}, trainer seq={args.seq}")
    x = np.memmap(Path(args.data) / "x.u16.bin", dtype=np.uint16, mode="r", shape=(rows, seq))
    y = np.memmap(Path(args.data) / "y.i16.bin", dtype=np.int16, mode="r", shape=(rows, seq))
    print(f"data rows={rows} tokens={rows*seq/1e6:.1f}M fill={meta.get('fill_ratio', 0):.3f}", flush=True)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(rows)
    n_val = min(args.val_rows, max(32, rows // 100))
    val_idx = perm[:n_val].copy()
    train_idx_all = perm[n_val:].copy()
    print(f"train rows={len(train_idx_all)} val rows={len(val_idx)}", flush=True)

    tok = Tokenizer.from_file(args.tokenizer)
    vocab_size = tok.get_vocab_size()
    model = TinyGPT(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        max_seq_len=args.seq,
        dropout=args.dropout,
        tie_weights=True,
    ).to(device)
    print(f"params={model.num_params()/1e6:.2f}M nonemb={model.num_params(True)/1e6:.2f}M device={device}", flush=True)

    if args.compile:
        model = torch.compile(model)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt_kwargs = dict(lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    try:
        opt = torch.optim.AdamW([
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], fused=torch.cuda.is_available(), **opt_kwargs)
    except TypeError:
        opt = torch.optim.AdamW([
            {"params": decay, "weight_decay": args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], **opt_kwargs)

    start_step = 0
    best_val = float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_state = dict(ck["model"])
        compiled = any(k.startswith("_orig_mod.") for k in model.state_dict())
        if compiled and not any(k.startswith("_orig_mod.") for k in resume_state):
            resume_state = {"_orig_mod." + k: v for k, v in resume_state.items()}
        model.load_state_dict(resume_state)
        start_step = int(ck.get("step", 0))
        # Validation loss is not comparable across different fine-tune data.
        best_val = float("inf")
        print(f"resumed model weights from {args.resume} at step {start_step}", flush=True)

    def batch_from(indices):
        xb = np.asarray(x[indices], dtype=np.int64)
        yb = np.asarray(y[indices], dtype=np.int64)
        return (
            torch.from_numpy(xb).to(device, non_blocking=True),
            torch.from_numpy(yb).to(device, non_blocking=True),
        )

    @torch.no_grad()
    def evaluate(max_rows=256):
        model.eval()
        losses = []
        use_rows = min(max_rows, len(val_idx))
        for off in range(0, use_rows, args.batch):
            ids = val_idx[off:off + args.batch]
            if len(ids) == 0:
                break
            xb, yb = batch_from(ids)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, loss = model(xb, yb)
            losses.append(float(loss.item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    history = {"step": [], "train_loss": [], "val_loss": [], "lr": [], "elapsed": [], "tokens_per_s": []}
    hist_path = out / "history.json"

    order = rng.permutation(train_idx_all)
    ptr = 0
    tokens_seen = 0
    t_start = time.time()
    t_log = time.time()
    log_tokens = 0
    running = 0.0
    run_cnt = 0

    def next_indices(bs):
        nonlocal ptr, order
        if ptr + bs > len(order):
            order = rng.permutation(train_idx_all)
            ptr = 0
        out_idx = order[ptr:ptr + bs]
        ptr += bs
        return out_idx

    print(f"start steps={args.steps} batch={args.batch} tokens/step={args.batch*seq}", flush=True)
    model.train()
    # --resume is weight-only continuation/fine-tuning. Keep the optimizer and
    # cosine schedule fresh for the new run rather than inheriting the old step.
    step = 0
    while step < args.steps:
        lr = lr_at(step, args.steps, args.warmup, args.lr, args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr

        idx = next_indices(args.batch)
        xb, yb = batch_from(idx)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, loss = model(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step += 1
        tokens_seen += args.batch * seq
        log_tokens += args.batch * seq
        running += float(loss.item())
        run_cnt += 1

        if step % 25 == 0 or step == 1:
            now = time.time()
            avg = running / max(1, run_cnt)
            tps = log_tokens / max(1e-9, now - t_log)
            print(f"step {step:5d}/{args.steps} loss {avg:.4f} lr {lr:.2e} tok/s {tps:,.0f} elapsed {(now-t_start)/60:.1f}m", flush=True)
            running = 0.0
            run_cnt = 0
            log_tokens = 0
            t_log = now

        if step % args.eval_every == 0 or step == args.steps:
            val = evaluate()
            elapsed = time.time() - t_start
            tps_total = tokens_seen / max(1e-9, elapsed)
            print(f"eval step {step}: val {val:.4f} ppl {math.exp(min(20, val)):.2f} total_tok/s {tps_total:,.0f}", flush=True)
            history["step"].append(step)
            history["train_loss"].append(float(loss.item()))
            history["val_loss"].append(val)
            history["lr"].append(lr)
            history["elapsed"].append(elapsed)
            history["tokens_per_s"].append(tps_total)
            hist_path.write_text(json.dumps(history, indent=2))
            if val < best_val:
                best_val = val
                save_model(model, args, vocab_size, step, val, out / "best.pt")
                print(f"  saved best val={val:.4f}", flush=True)

        if step % args.save_every == 0:
            save_model(model, args, vocab_size, step, best_val, out / "last.pt")

    save_model(model, args, vocab_size, step, best_val, out / "final.pt")
    print(f"done best_val={best_val:.4f} elapsed={(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
