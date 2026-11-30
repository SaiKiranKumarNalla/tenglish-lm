"""Tokenizer metrics. All of them are computed from `tokenizer.encode(text) -> list[str]`.

fertility          tokens per whitespace-separated word of the ORIGINAL text (lower = shorter sequences)
chars_per_token    characters of the original text per token (higher = each token carries more)
unk_rate           share of tokens that are the tokenizer's unknown token
roundtrip          share of lines where decode(encode(x)) equals the (preprocessed) x, ignoring extra whitespace
vocab_util         distinct tokens actually used / vocabulary size
renyi_eff          Renyi efficiency (Zouhar et al. 2023): H_alpha(token distribution) / log(vocab size), alpha = 2.5
side_per_word      side-channel pieces per word (phonokey only): the price of losslessness, included in fertility
consistency        the project's spelling-consistency score: for words spelled several ways, the average pairwise
                   Jaccard overlap between the token sets of two spellings (1.0 = identical tokens)
"""
from __future__ import annotations

import itertools
import math
import random
import re
from collections import Counter

from tlm.romanizer import romanize_word

_TELUGU = re.compile(r"[ఀ-౿]")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def renyi_efficiency(counts: Counter, vocab_size: int, alpha: float = 2.5) -> float | None:
    total = sum(counts.values())
    if total == 0 or vocab_size <= 1:
        return None
    s = sum((c / total) ** alpha for c in counts.values())
    return (math.log(s) / (1 - alpha)) / math.log(vocab_size)


def view_metrics(tok, texts: list[str], alpha: float = 2.5) -> dict:
    prep = getattr(tok, "prep", lambda s: s)
    content = getattr(tok, "content_pieces", None)
    n_tok = words = chars = unk = side = 0
    counts: Counter = Counter()
    rt_ok = rt_n = 0
    rt_supported = True
    for t in texts:
        pieces = tok.encode(t)
        n_tok += len(pieces)
        words += len(t.split())
        chars += len(t)
        counts.update(pieces)
        if content:
            side += len(pieces) - len(content(pieces))
        if tok.unk_token is not None:
            unk += sum(1 for p in pieces if p == tok.unk_token)
        if rt_supported:
            try:
                rt_ok += _norm(tok.decode(pieces)) == _norm(prep(t))
                rt_n += 1
            except NotImplementedError:
                rt_supported = False
            except Exception:  # noqa: BLE001 - a decoder that crashes did not round-trip
                rt_n += 1
    if n_tok == 0:
        return {}
    return {
        "n_lines": len(texts), "n_tokens": n_tok,
        "fertility": n_tok / words, "chars_per_token": chars / n_tok,
        "unk_rate": unk / n_tok if tok.unk_token is not None else 0.0,
        "roundtrip": rt_ok / rt_n if rt_supported and rt_n else None,
        "vocab_util": len(counts) / tok.vocab_size if tok.vocab_size else None,
        "renyi_eff": renyi_efficiency(counts, tok.vocab_size, alpha),
        "side_per_word": side / words if content else None,
    }


def spelling_variants(words: list[str], n_variants: int = 8, seed: int = 0) -> dict[str, list[str]]:
    """For each Telugu word, up to `n_variants` different romanized spellings (existing Stage 2 recipe)."""
    rng = random.Random(seed)
    out = {}
    for w in words:
        draws = {romanize_word(w, rng, False, rng.choice([0, 0, .5, 1.5])) for _ in range(30)}
        v = sorted(draws)[:n_variants]  # sorted so the result does not depend on set ordering
        if len(v) >= 2:
            out[w] = v
    return out


def probe_words(test_te: list[str], max_words: int = 600) -> list[str]:
    counts = Counter(w.strip(".,!?\"'()") for line in test_te for w in line.split())
    return [w for w, _ in counts.most_common() if _TELUGU.search(w)][:max_words]


def consistency(tok, variants: dict[str, list[str]]) -> float | None:
    """Scored on the content stream: side-channel pieces (phonokey) carry spelling on purpose and are excluded."""
    content = getattr(tok, "content_pieces", lambda p: p)
    scores = []
    for v in variants.values():
        sets = [set(content(tok.encode(x))) for x in v]
        scores += [len(p & q) / len(p | q) for p, q in itertools.combinations(sets, 2) if p | q]
    return sum(scores) / len(scores) if scores else None
