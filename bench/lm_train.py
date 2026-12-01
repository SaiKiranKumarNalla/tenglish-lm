"""Downstream LM evaluation: does the tokenizer change how well a small LM learns Tenglish?

For each tokenizer's encoded data (bench/lm_prep.py), train the same small GPT from scratch on the same text for the
same number of epochs, then report bits per ORIGINAL character on held-out text:
    BPC = total negative log2-likelihood of the test token sequence / number of characters in the original text.
This is comparable across lossless tokenizers (Dakshina sec. 4.1; Mielke et al. 2019). Two seeds per tokenizer.

Runs on a Kaggle T4 (or any GPU):  python lm_train.py INPUT_DIR OUTPUT_DIR [--epochs 3] [--seeds 0,1] [--quick]
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.h, self.drop = h, drop

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, d=384, layers=6, heads=6, ctx=256, drop=0.1):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):   # GPT-2 style: small init, otherwise the tied embedding/softmax starts with huge logits
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.size(1), device=x.device))
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln(h))


def stream(arr, sep):
    """Flatten lines into one stream; -1 separators become a dedicated <sep> id (counted as a predicted token)."""
    a = arr.astype(np.int64)
    a[a < 0] = sep
    return torch.from_numpy(a)


@torch.no_grad()
def nll_bits(model, data, ctx, dev, bs=64):
    """Total -log2 p over the stream, scored with non-overlapping windows of ctx tokens (first token unscored)."""
    model.eval()
    n = (len(data) - 1) // ctx * ctx
    x = data[:n].view(-1, ctx)
    y = data[1:n + 1].view(-1, ctx)
    tot = 0.0
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            logits = model(x[i:i + bs].to(dev))
        tot += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y[i:i + bs].to(dev).reshape(-1),
                               reduction="sum").item()
    return tot / math.log(2), n


def run(path, seed, a, dev):
    z = np.load(path)
    V = int(z["vocab_size"]) + 1
    sep = V - 1
    train = stream(z["train"], sep)
    torch.manual_seed(seed)
    model = GPT(V, ctx=a.ctx).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    steps_per_epoch = (len(train) - 1) // (a.ctx * a.bs)
    total = max(1, int(steps_per_epoch * a.epochs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for step in range(total):
        model.train()
        idx = torch.randint(0, len(train) - a.ctx - 1, (a.bs,), generator=g)
        x = torch.stack([train[i:i + a.ctx] for i in idx]).to(dev)
        y = torch.stack([train[i + 1:i + a.ctx + 1] for i in idx]).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            loss = F.cross_entropy(model(x).float().reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % max(1, total // 5) == 0:
            print(f"  step {step}/{total} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    out = {"vocab": V, "train_tokens": len(train), "steps": total, "seconds": round(time.time() - t0),
           "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    for view in ("tenglish", "human"):
        data = stream(z[f"test_{view}"], sep)
        bits, n = nll_bits(model, data, a.ctx, dev)
        chars = int(z[f"chars_{view}"]) * n / len(data)        # characters covered by the scored tokens
        out[f"bpc_{view}"] = bits / chars
        out[f"bits_per_token_{view}"] = bits / n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.seeds = 0.02, "0"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for path in sorted(glob.glob(os.path.join(a.inp, "**", "*.npz"), recursive=True)):
        name = os.path.basename(path)[:-4]
        res[name] = []
        for s in map(int, a.seeds.split(",")):
            print(f"== {name} seed {s}", flush=True)
            r = run(path, s, a, dev)
            print(f"   {json.dumps(r)}", flush=True)
            res[name].append(r)
            json.dump(res, open(os.path.join(a.out, "lm_results.json"), "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
