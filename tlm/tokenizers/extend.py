"""S6: extend an existing byte-level BPE tokenizer (Mistral Tekken, OpenAI o200k) with Tenglish merges.

Method ("continued BPE"): split the new-domain text with the base tokenizer's own pre-tokenizer regex, encode each
pre-token with the base tokenizer, then keep running the BPE algorithm: repeatedly merge the most frequent adjacent
pair of tokens and append the merged byte string as a new token with the next free rank.

Why this way (decision D4/D5 in docs/STUDY_DESIGN.md):
- every original token and its id are unchanged, so the base model's embeddings stay valid; only the new rows need
  initialising and training (Chinese-LLaMA, Cui et al. 2023, and OpenHathi did the same for other languages);
- new tokens are built FROM existing tokens, so tiktoken's rank-ordered merging reaches them and decoding is exact
  (lossless: bytes in, same bytes out);
- the merge budget (number of new tokens) is a single knob we can sweep against cost and robustness.

Optional `prep` (e.g. the phonetic key) is applied to the training text AND at encode time, to test "extend on
normalised text" (lossy) against "extend on raw text" (lossless).
"""
from __future__ import annotations

from collections import Counter, defaultdict

import regex

from .base import register
from .pretrained import TokenizerUnavailable, _BytePieceTok


def _base_encoding(base: str):
    """(tiktoken Encoding, number of ids reserved before the BPE ranks) for a base tokenizer name."""
    if base == "tekken":
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        tk = MistralTokenizer.v3(is_tekken=True).instruct_tokenizer.tokenizer
        return tk._model, tk.num_special_tokens
    import tiktoken
    return tiktoken.get_encoding(base), 0


def continue_bpe(enc, texts, n_new: int, min_freq: int = 2):
    """Learn up to n_new merges on top of `enc`. Returns the list of new tokens (bytes) in merge order."""
    pat = regex.compile(enc._pat_str)
    words = Counter(m for t in texts for m in pat.findall(t))
    seqs = [[enc.decode_single_token_bytes(i) for i in enc.encode_ordinary(w)] for w in words]
    freq = list(words.values())
    pairs: Counter = Counter()
    where: dict[tuple, set] = defaultdict(set)
    for wi, s in enumerate(seqs):
        for a, b in zip(s, s[1:]):
            pairs[(a, b)] += freq[wi]
            where[(a, b)].add(wi)
    known = set(enc._mergeable_ranks)
    new = []
    while len(new) < n_new and pairs:
        (a, b), c = pairs.most_common(1)[0]
        if c < min_freq:
            break
        ab = a + b
        if ab not in known:
            new.append(ab)
            known.add(ab)
        for wi in list(where.pop((a, b), ())):
            s, f = seqs[wi], freq[wi]
            for x, y in zip(s, s[1:]):            # remove this word's old pairs
                pairs[(x, y)] -= f
                if pairs[(x, y)] <= 0:
                    del pairs[(x, y)]
                where[(x, y)].discard(wi)
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(ab)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            seqs[wi] = out
            for x, y in zip(out, out[1:]):        # add the new pairs
                pairs[(x, y)] += f
                where[(x, y)].add(wi)
        pairs.pop((a, b), None)
    return new


class ExtendedTok(_BytePieceTok):
    is_pretrained = False

    def __init__(self, enc, n_reserved, new_tokens, name, base, prep=None):
        import tiktoken
        ranks = dict(enc._mergeable_ranks)
        for tok in new_tokens:
            ranks[tok] = len(ranks)
        self.enc = tiktoken.Encoding(name=name, pat_str=enc._pat_str, mergeable_ranks=ranks, special_tokens={})
        self.name, self.base, self.prep_fn = name, base, prep
        self.family = f"extended-{base}"
        self.n_new = len(new_tokens)
        self.vocab_size = n_reserved + len(ranks)

    def _ids(self, text):
        return self.enc.encode_ordinary(self.prep_fn(text) if self.prep_fn else text)

    def _bytes(self, i):
        return self.enc.decode_single_token_bytes(i)


@register("extend")
def build_extended(texts, vocab_size=8000, name=None, workdir=None, base="tekken", prep=None, **kw):
    """vocab_size = number of NEW tokens added to the base tokenizer."""
    try:
        enc, reserved = _base_encoding(base)
    except Exception as e:  # noqa: BLE001
        raise TokenizerUnavailable(f"extend base {base}: {e}") from e
    from .preprocess import get_preprocessor
    p = get_preprocessor(prep) if prep else None
    train = [p(t) for t in texts] if p else list(texts)
    new = continue_bpe(enc, train, vocab_size)
    return ExtendedTok(enc, reserved, new, name or f"{base}+{len(new)}", base, p)
