"""Tokenizer metrics. All of them are computed from `tokenizer.encode(text) -> list[str]`.

fertility          tokens per whitespace-separated word of the ORIGINAL text (lower = shorter sequences)
chars_per_token    characters of the original text per token (higher = each token carries more)
unk_rate           share of tokens that are the tokenizer's unknown token
roundtrip          share of lines where decode(encode(x)) equals the ORIGINAL x (ignoring extra whitespace): can the user's
                   exact text be recovered? Lossy preprocessing (phonetic key, transliteration) scores low here.
roundtrip_prep     the same against the preprocessed text: does the tokenizer itself lose anything?
vocab_util         distinct tokens actually used / vocabulary size
renyi_eff          Renyi efficiency (Zouhar et al. 2023): H_alpha(token distribution) / log(vocab size), alpha = 2.5
side_per_word      side-channel pieces per word (phonokey only): the price of losslessness, included in fertility
consistency        raw spelling consistency: for words spelled several ways, the average pairwise Jaccard overlap
                   between the token sets of two spellings (1.0 = identical tokens)
consistency_chance the same overlap for two spellings of DIFFERENT words (chance level). Raw Jaccard rewards cutting
                   words into tiny pieces (short pieces like "a", "u" overlap by accident), so it must be corrected:
consistency_adj    chance-corrected consistency, kappa-style: (raw - chance) / (1 - chance). 0 = no better than
                   unrelated words, 1 = every spelling gets identical tokens. This is the headline robustness number.
consistency_exact  share of spelling pairs that get exactly the same token sequence
ms_per_kword       encoding time in milliseconds per 1,000 words (tokenizer speed on this machine)
"""
from __future__ import annotations

import itertools
import math
import time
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
    rt_ok = rt_n = rt_prep = 0
    rt_supported = True
    enc_time = 0.0
    for t in texts:
        t0 = time.perf_counter()
        pieces = tok.encode(t)
        enc_time += time.perf_counter() - t0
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
                d = _norm(tok.decode(pieces))
                rt_ok += d == _norm(t)
                rt_prep += d == _norm(prep(t))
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
        "roundtrip_prep": rt_prep / rt_n if rt_supported and rt_n else None,
        "vocab_util": len(counts) / tok.vocab_size if tok.vocab_size else None,
        "renyi_eff": renyi_efficiency(counts, tok.vocab_size, alpha),
        "side_per_word": side / words if content else None,
        "ms_per_kword": 1e6 * enc_time / words if words else None,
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


def _jacc(p, q):
    return len(p & q) / len(p | q) if p | q else None


def consistency_report(tok, variants: dict[str, list[str]], seed: int = 0) -> dict:
    """Raw, chance-level, chance-corrected and exact-match spelling consistency (see module docstring).
    Scored on the content stream: side-channel pieces (phonokey) carry spelling on purpose and are excluded."""
    content = getattr(tok, "content_pieces", lambda p: p)
    enc = {w: [tuple(content(tok.encode(x))) for x in v] for w, v in variants.items()}
    same, exact = [], []
    for seqs in enc.values():
        for a, b in itertools.combinations(seqs, 2):
            j = _jacc(set(a), set(b))
            if j is not None:
                same.append(j)
                exact.append(a == b)
    if not same:
        return {"consistency": None, "consistency_chance": None, "consistency_adj": None, "consistency_exact": None}
    rng = random.Random(seed)
    words = list(enc)
    chance = []
    for _ in range(len(same) if len(words) >= 2 else 0):                      # same number of pairs, each from two different words
        w1, w2 = rng.sample(words, 2)
        j = _jacc(set(rng.choice(enc[w1])), set(rng.choice(enc[w2])))
        if j is not None:
            chance.append(j)
    raw = sum(same) / len(same)
    ch = sum(chance) / len(chance) if chance else None
    return {"consistency": raw, "consistency_chance": ch,
            "consistency_adj": (raw - ch) / (1 - ch) if ch is not None and ch < 1 else None,
            "consistency_exact": sum(exact) / len(exact)}


def consistency(tok, variants: dict[str, list[str]]) -> float | None:
    """Raw consistency only (kept for older callers); prefer consistency_report."""
    return consistency_report(tok, variants)["consistency"]
