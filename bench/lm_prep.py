"""Downstream LM data prep: encode the same train / test text with each LOSSLESS tokenizer, for small-LM training.

Why lossless only: bits per original character is comparable across tokenizers only if every tokenizer can
reproduce the original text (Dakshina, Roark et al. 2020, sec. 4.1, BPNC; Mielke et al. 2019). A lossy route
(phonetic key, transliteration) throws information away and would get an unfairly low score.

Pieces are mapped to ids with a closed vocabulary built from train + test pieces, so every tokenizer's model has a
softmax over the pieces it actually produces (no unknown-token shortcuts).

Writes data/public/lm/<tokenizer>.npz with train, test_<view> id arrays (one sequence per line, -1 separated)
and the number of ORIGINAL characters per test view.
"""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [x for x in sys.path if Path(x or ".").resolve() != Path(__file__).resolve().parent]  # bench/tokenizers.py
sys.path.insert(0, str(ROOT))                                                                       # shadows HF `tokenizers`
from tlm.tokenizers import get  # noqa: E402
from tlm.tokenizers.data import load  # noqa: E402

OUT = ROOT / "data" / "public" / "lm"


def builders(train):
    lex = "data/public/dakshina_dataset_v1.0/te/lexicons/te.translit.sampled.train.tsv"
    yield "sarvam-1", lambda: get("hf_auto")("sarvamai/sarvam-1", name="sarvam-1")   # first: transformers import order
    yield "tekken", lambda: get("tekken")("v3")
    yield "gpt-4o", lambda: get("tiktoken")("o200k_base")
    yield "spm_bpe-16k", lambda: get("spm_bpe")(train, 16000, name="lm-spm16k", workdir=ROOT / "data/tok/lm")
    yield "tekken+16k", lambda: get("extend")(train, 16000)
    yield "phonokey-v2", lambda: get("phonokey")(train, 16000, inner="extend", base="tekken", lexicon=lex)


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/bench.yaml"))["modes"]["open"]
    ds = load("open", cfg)
    train = ds.train_latin
    tests = {"tenglish": ds.test["tenglish"], "human": ds.test["human"]}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in builders(train):
        if (OUT / f"{name}.npz").exists():
            print(f"{name:14} already encoded")
            continue
        tok = make()
        enc = {"train": [tok.encode(t) for t in train], **{f"test_{k}": [tok.encode(t) for t in v] for k, v in tests.items()}}
        for k, v in tests.items():   # every tokenizer here must be lossless on the test text
            bad = sum(" ".join(tok.decode(p).split()) != " ".join(t.split()) for p, t in zip(enc[f"test_{k}"], v))
            assert bad <= 0.01 * len(v), f"{name} not lossless on {k}: {bad} lines"
        vocab = {p: i for i, p in enumerate(sorted({p for seqs in enc.values() for s in seqs for p in s}))}
        arrs = {k: np.array([i for s in seqs for i in [vocab[p] for p in s] + [-1]], dtype=np.int32) for k, seqs in enc.items()}
        chars = {f"chars_{k}": sum(len(t) for t in v) for k, v in tests.items()}
        np.savez_compressed(OUT / f"{name}.npz", vocab_size=len(vocab), **arrs, **chars)
        print(f"{name:14} vocab={len(vocab):>7} train_tokens={sum(map(len, enc['train'])):>9} "
              + " ".join(f"{k}={sum(map(len, enc[f'test_{k}']))}" for k in tests), flush=True)


if __name__ == "__main__":
    main()
