"""Roman -> Telugu-script word transliterator (baseline for strategy S3: "transliterate back, then tokenize").

Same setup as the Dakshina paper's transformer baseline (Roark et al. 2020, sec. 4.2): character-level
encoder-decoder trained on the Dakshina romanization lexicon (train split, each pair repeated as often as it was
attested), evaluated on the dev split by top-1 CER / WER. Their reported Telugu result: CER 6.2, WER 32.4.

Self-contained (only torch) so it runs on a fresh Colab VM:
    python xlit_train.py DATA_DIR OUT_DIR [--epochs N] [--quick]
DATA_DIR has te.translit.sampled.{train,dev,test}.tsv and words.txt (Latin words to transliterate).
OUT_DIR gets: metrics.json, xlit_map.tsv (word -> Telugu), model.pt
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

PAD, BOS, EOS = 0, 1, 2


def read_lex(p):
    rows = []
    for line in open(p, encoding="utf-8"):
        te, rom, n = line.rstrip("\n").split("\t")
        rows.append((rom.lower(), te, int(n)))
    return rows


class Vocab:
    def __init__(self, strings):
        chars = sorted({c for s in strings for c in s})
        self.itos = ["<pad>", "<s>", "</s>", "<unk>"] + chars
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def enc(self, s):
        return [BOS] + [self.stoi.get(c, 3) for c in s] + [EOS]

    def dec(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i > 3:
                out.append(self.itos[i])
        return "".join(out)


class Model(nn.Module):
    def __init__(self, ns, nt, d=256, layers=3, heads=4, ff=1024, drop=0.2, maxlen=64):
        super().__init__()
        self.se, self.te = nn.Embedding(ns, d, padding_idx=PAD), nn.Embedding(nt, d, padding_idx=PAD)
        self.pos = nn.Embedding(maxlen, d)
        self.tf = nn.Transformer(d, heads, layers, layers, ff, drop, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, nt)
        self.d = d

    def emb(self, e, x):
        return e(x) * math.sqrt(self.d) + self.pos(torch.arange(x.size(1), device=x.device))[None]

    def forward(self, src, tgt_in):
        mask = self.tf.generate_square_subsequent_mask(tgt_in.size(1), device=src.device)
        h = self.tf(self.emb(self.se, src), self.emb(self.te, tgt_in), tgt_mask=mask,
                    src_key_padding_mask=src == PAD, tgt_key_padding_mask=tgt_in == PAD,
                    memory_key_padding_mask=src == PAD)
        return self.out(h)

    @torch.no_grad()
    def greedy(self, src, maxlen=40):
        mem = self.tf.encoder(self.emb(self.se, src), src_key_padding_mask=src == PAD)
        ys = torch.full((src.size(0), 1), BOS, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(maxlen):
            mask = self.tf.generate_square_subsequent_mask(ys.size(1), device=src.device)
            h = self.tf.decoder(self.emb(self.te, ys), mem, tgt_mask=mask, memory_key_padding_mask=src == PAD)
            nxt = self.out(h[:, -1]).argmax(-1)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == EOS
            if done.all():
                break
        return ys[:, 1:].tolist()


def pad(seqs):
    m = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (m - len(s)) for s in seqs])


def edit(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


def translit(model, sv, tv, words, dev, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(words), bs):
        src = pad([sv.enc(w)[:62] for w in words[i:i + bs]]).to(dev)
        out += [tv.dec(y) for y in model.greedy(src)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline")
    a = ap.parse_args()
    D, O = Path(a.data), Path(a.out)
    O.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train, valid = read_lex(D / "te.translit.sampled.train.tsv"), read_lex(D / "te.translit.sampled.dev.tsv")
    words = [w.strip() for w in open(D / "words.txt", encoding="utf-8") if w.strip()]
    if a.quick:
        train, valid, words, a.epochs = train[:3000], valid[:300], words[:200], 2
    sv, tv = Vocab([r for r, _, _ in train] + words), Vocab([t for _, t, _ in train])
    pairs = [(sv.enc(r)[:62], tv.enc(t)[:62]) for r, t, n in train for _ in range(n)]   # repeat by attestation
    model = Model(len(sv.itos), len(tv.itos)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    bs = 512
    steps = a.epochs * math.ceil(len(pairs) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
    t0 = time.time()
    print(f"device={dev} train_pairs={len(pairs)} dev_pairs={len(valid)} words={len(words)} params="
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M", flush=True)
    for ep in range(a.epochs):
        model.train()
        random.shuffle(pairs)
        tot = 0.0
        for i in range(0, len(pairs), bs):
            b = pairs[i:i + bs]
            src, tgt = pad([s for s, _ in b]).to(dev), pad([t for _, t in b]).to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(src, tgt[:, :-1])
                loss = lossf(logits.float().reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / len(pairs):.3f} {time.time() - t0:.0f}s", flush=True)

    hyp = translit(model, sv, tv, [r for r, _, _ in valid], dev)
    ref = [t for _, t, _ in valid]
    cer = sum(edit(h, r) for h, r in zip(hyp, ref)) / sum(len(r) for r in ref)
    wer = sum(h != r for h, r in zip(hyp, ref)) / len(ref)
    m = {"dev_cer": 100 * cer, "dev_wer": 100 * wer, "dakshina_paper_transformer_te": {"cer": 6.2, "wer": 32.4},
         "epochs": a.epochs, "train_pairs": len(pairs), "seconds": round(time.time() - t0), "device": dev,
         "examples": [[r, h, t] for (r, t, _), h in list(zip(valid, hyp))[:15]]}
    json.dump(m, open(O / "metrics.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in m.items() if k != "examples"}), flush=True)

    out = translit(model, sv, tv, words, dev)
    with open(O / "xlit_map.tsv", "w", encoding="utf-8") as f:
        f.writelines(f"{w}\t{t}\n" for w, t in zip(words, out))
    torch.save({"model": model.state_dict(), "src": sv.itos, "tgt": tv.itos}, O / "model.pt")
    print("wrote", O, flush=True)


if __name__ == "__main__":
    main()
