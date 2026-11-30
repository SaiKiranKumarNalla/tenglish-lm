"""Datasets for the tokenizer benchmark, in two modes.

public   works from files that are in the repo: docs/eval/normalization_dakshina300.jsonl (300 real,
         human-romanized sentences with their Telugu) plus synthetic spellings made by tlm/romanizer.py.
         Split train/test deterministically by a hash of the Telugu text.
corpus   the private movie corpus at data/romanized/{train,test}.jsonl (made by stages/s1_romanizer.py).
         The real-human view still comes from the Dakshina file (test only).

Either way the result is a `Dataset`:
    train_te      Telugu-script training lines
    train_latin   romanized training lines (canonical + noisy spellings)
    test          {"te": [...], "canon": [...], "noisy": [...], "human": [...]}   (aligned, same sentences in public mode)
"""
from __future__ import annotations

import json
import random
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from tlm.romanizer import TELUGU_WORD, romanize

ROOT = Path(__file__).resolve().parents[2]
DAKSHINA = ROOT / "docs" / "eval" / "normalization_dakshina300.jsonl"
# te/canon/noisy/human: original modes. open mode adds en (English), cm (code-mixed, Telugu script + English words),
# tenglish (casual romanized, code-mixed). NATIVE_VIEWS are measured as-is; LATIN_VIEWS also get preprocessors.
VIEWS = ["en", "te", "cm", "canon", "noisy", "tenglish", "human"]
LATIN_VIEWS = ["canon", "noisy", "tenglish", "human"]
NATIVE_VIEWS = ["en", "te", "cm"]
PUBLIC = ROOT / "data" / "public"


@dataclass
class Dataset:
    mode: str
    train_te: list[str]
    train_latin: list[str]
    test: dict[str, list[str]]
    info: dict = field(default_factory=dict)
    variants: dict[str, list[str]] | None = None   # real spelling variants per word (open mode), else synthetic


def _seed(text: str, k: int, base: int = 0) -> int:
    return zlib.crc32(f"{base}:{k}:{text}".encode("utf-8"))


def _dakshina(path=DAKSHINA) -> list[dict]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    return [r for r in rows if TELUGU_WORD.search(r["true_telugu"]) and r["romanized_input"].strip()]


def load_public(cfg: dict) -> Dataset:
    seed = cfg.get("seed", 0)
    frac, n_var = cfg.get("train_fraction", 0.7), cfg.get("train_noisy_variants", 12)
    train, test = [], []
    for r in _dakshina():
        (train if zlib.crc32(r["true_telugu"].encode("utf-8")) % 1000 < frac * 1000 else test).append(r)
    train_te = [r["true_telugu"] for r in train]
    train_latin = []
    for r in train:
        te = r["true_telugu"]
        train_latin.append(romanize(te, canonical=True))
        train_latin += [romanize(te, random.Random(_seed(te, k, seed))) for k in range(n_var)]
    t = {"te": [r["true_telugu"] for r in test],
         "canon": [romanize(r["true_telugu"], canonical=True) for r in test],
         "noisy": [romanize(r["true_telugu"], random.Random(_seed(r["true_telugu"], -1, seed))) for r in test],
         "human": [r["romanized_input"] for r in test]}
    return Dataset("public", train_te, train_latin, t,
                   {"source": "docs/eval/normalization_dakshina300.jsonl", "train_sentences": len(train),
                    "test_sentences": len(test), "train_latin_lines": len(train_latin)})


def load_corpus(cfg: dict, root: Path = ROOT) -> Dataset:
    d = root / "data" / "romanized"
    if not (d / "train.jsonl").exists() or not (d / "test.jsonl").exists():
        raise SystemExit(f"--data corpus needs {d}/train.jsonl and test.jsonl (see docs/TOKENIZERS.md, Colab section). "
                         "Use --data public to run without the private corpus.")
    load = lambda s: [json.loads(l) for l in open(d / f"{s}.jsonl", encoding="utf-8")]  # noqa: E731
    rng = random.Random(cfg.get("seed", 0))
    train, test = load("train"), load("test")
    for rows, key in ((train, "max_train_lines"), (test, "max_test_lines")):
        if len(rows) > cfg.get(key, 10**9):
            rng.shuffle(rows)
            del rows[cfg[key]:]
    human = _dakshina(root / cfg.get("human_eval", "docs/eval/normalization_dakshina300.jsonl")) \
        if (root / cfg.get("human_eval", "")).exists() else []
    t = {"te": [r["te"] for r in test], "canon": [r["canon"] for r in test],
         "noisy": [r["noisy"][0] for r in test], "human": [r["romanized_input"] for r in human]}
    return Dataset("corpus", [r["te"] for r in train], [x for r in train for x in [r["canon"], *r["noisy"]]], t,
                   {"source": "data/romanized/{train,test}.jsonl", "train_lines": len(train), "test_lines": len(test),
                    "human_sentences": len(human)})


def _split(key: str, dev: float, test: float) -> str:
    h = zlib.crc32(key.encode("utf-8")) % 10_000 / 10_000
    return "test" if h < test else "dev" if h < test + dev else "train"


def dakshina_variants(path: Path, min_spellings: int = 2, max_words: int | None = None) -> dict[str, list[str]]:
    """Telugu word -> its human-attested romanizations (Dakshina lexicon), most attested first."""
    lex: dict[str, list[tuple[int, str]]] = {}
    for line in open(path, encoding="utf-8"):
        te, rom, n = line.rstrip("\n").split("\t")
        lex.setdefault(te, []).append((-int(n), rom))
    out = {te: [r for _, r in sorted(v)] for te, v in lex.items() if len(v) >= min_spellings}
    return dict(sorted(out.items())[:max_words]) if max_words else out


def load_open(cfg: dict, root: Path = ROOT) -> Dataset:
    """Openly licensed data only (no private corpus):
    IndicCMix te (MIT; ai4bharat/IndicCMix te.parquet): same sentence as en / te / cm / tenglish, split by the English
      sentence so all views of one sentence stay in one split. LLM-generated, formal register.
    Dakshina te (CC BY-SA): 10k human-romanized Wikipedia sentences (`human` view, test split) and the romanization
      lexicon (real spelling variants, used for the consistency metric; test lexicon so no word is seen in training)."""
    import pandas as pd
    pub = root / "data" / "public"
    icm, dak = pub / "indiccmix" / "te.parquet", pub / "dakshina_dataset_v1.0" / "te"
    if not icm.exists() or not dak.exists():
        raise SystemExit(f"--data open needs {icm} and {dak} (see docs/DATA_CARD.md: download steps)")
    df = pd.read_parquet(icm, columns=["english", "native_script_codemixed", "full_native_script", "romanized_casual"])
    df["split"] = [_split(e, cfg.get("dev_fraction", 0.05), cfg.get("test_fraction", 0.05)) for e in df.english]
    tr = df[df.split == "train"].sample(frac=1, random_state=cfg.get("seed", 0)).head(cfg.get("max_train_lines", 10**9))
    te_ = df[df.split == "test"].sample(frac=1, random_state=cfg.get("seed", 0)).head(cfg.get("max_test_lines", 10**9))
    human = [l.split("\t")[1].strip() for l in open(dak / "romanized" / "te.romanized.rejoined.tsv", encoding="utf-8")
             if l.count("\t") == 1]
    rng = random.Random(cfg.get("seed", 0))
    human = rng.sample(human, min(len(human), cfg.get("max_test_lines", 10**9)))
    variants = dakshina_variants(dak / "lexicons" / "te.translit.sampled.test.tsv", 2, cfg.get("max_probe_words"))
    test = {"en": list(te_.english), "te": list(te_.full_native_script), "cm": list(te_.native_script_codemixed),
            "tenglish": list(te_.romanized_casual), "human": human}
    return Dataset("open", list(tr.full_native_script) + list(tr.native_script_codemixed), list(tr.romanized_casual),
                   test, {"source": "IndicCMix te (MIT) + Dakshina te (CC BY-SA)", "train_sentences": len(tr),
                          "test_sentences": len(te_), "human_sentences": len(human),
                          "variant_words": len(variants)}, variants)


def load(mode: str, cfg: dict) -> Dataset:
    return {"public": load_public, "corpus": load_corpus, "open": load_open}[mode](cfg)
