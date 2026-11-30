"""phonokey: a lossless, spelling-robust tokenizer for romanized Telugu.

The phonetic key (tlm.textnorm) makes spellings of one word identical (`yenti`, `enti` -> `enti`), which nearly
doubles spelling consistency, but it is lossy: the original spelling cannot be rebuilt. phonokey keeps the key's
robustness and adds back exactly the information the key throws away, as a separate, sparse side channel.

    encode(text) = inner.encode(phonetic_key(text))  +  side pieces
                   ^ content stream: identical for          ^ only for words whose spelling is NOT the most
                     every spelling of a word                 common one seen in training for that key

Side pieces (all start with SIDE, so they never collide with content pieces):
    ⟦3:2       word 3 uses the 2nd most frequent spelling of its key (rank 0 = default = no piece at all)
    ⟦3+i@5     word 3 is a spelling never seen in training: rebuilt from its key by small edits
    ⟦3~v>w@2     (+ insert, ~ replace, - delete, at a character position of the key). A closed, tiny
    ⟦3-1@4       vocabulary that generalises to unseen words, unlike storing the spelling literally.
    ⟦3^        word 3 is Capitalized
    ⟦3=WoRd    mixed-case word: stored literally (rare)

decode(pieces) rebuilds the key text from the content pieces with the inner tokenizer, then restores every word's
spelling from the side pieces and the learned spelling table, so decode(encode(x)) == x for any text whose content
the inner tokenizer can round-trip.

Why this split matters: a language model that reads only the content stream sees one sequence per word however it
is typed (robust); the side stream is cheap because most people type the common spelling, and its cost is measured
directly (side pieces per word) instead of being hidden in a lossy preprocessing step.
"""
from __future__ import annotations

import re
from pathlib import Path
from difflib import SequenceMatcher
from collections import Counter, defaultdict

from tlm.textnorm import _key, phonetic_key

from .base import BaseTokenizer, get, register

SIDE = "⟦"
_WORD = re.compile(r"[A-Za-z]+")       # words in the original text (same runs phonetic_key rewrites, before lowercasing)
_KEYWORD = re.compile(r"[a-z]+")       # the same runs in the key text
_SIDE_PIECE = re.compile(r"⟦(\d+)(?::(\d+)|=(.+)|(\^)|([+~-].*@\d+))$")


def spelling_edits(key: str, word: str) -> list[str]:
    """Edit ops that turn `key` into `word`: +chars@pos, ~old>new@pos, -n@pos (positions index the key)."""
    ops = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, key, word, autojunk=False).get_opcodes():
        if tag == "insert":
            ops.append(f"+{word[j1:j2]}@{i1}")
        elif tag == "replace":
            ops.append(f"~{key[i1:i2]}>{word[j1:j2]}@{i1}")
        elif tag == "delete":
            ops.append(f"-{i2 - i1}@{i1}")
    return ops


def apply_edits(key: str, ops: list[str]) -> str:
    chars = list(key)
    def pos(op):
        return int(op.rsplit("@", 1)[1])
    for op in sorted(ops, key=pos, reverse=True):   # right to left, so earlier positions stay valid
        body, at = op.rsplit("@", 1)
        at = int(at)
        if body[0] == "+":
            chars[at:at] = list(body[1:])
        elif body[0] == "~":
            old, new = body[1:].split(">", 1)
            chars[at:at + len(old)] = list(new)
        else:
            del chars[at:at + int(body[1:])]
    return "".join(chars)


def learn_spelling_table(texts, lexicon=None) -> dict[str, list[str]]:
    """key -> spellings of that key seen in training, most frequent first (ties broken alphabetically).
    `lexicon`: optional Dakshina-style TSV (native, romanization, attestations); each attested human spelling is
    counted as often as annotators produced it. This is where real spelling variation comes from."""
    seen: dict[str, Counter] = defaultdict(Counter)
    for t in texts:
        for w in _WORD.findall(t):
            lw = w.lower()
            seen[_key(lw)][lw] += 1
    if lexicon:
        for line in open(lexicon, encoding="utf-8"):
            _, rom, n = line.rstrip("\n").split("\t")
            for w in _WORD.findall(rom.lower()):
                seen[_key(w)][w] += int(n)
    return {k: [w for w, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))] for k, c in seen.items()}


class PhonoKeyTok(BaseTokenizer):
    is_pretrained = False

    def __init__(self, inner, table: dict[str, list[str]], name: str, max_rank: int = 15):
        self.inner, self.table, self.name, self.max_rank = inner, table, name, max_rank
        self.family = f"phonokey/{inner.family}"
        self.unk_token = inner.unk_token
        # Content vocabulary + rank pieces + capital flag. Position indices and literal spellings are open-ended;
        # they are counted in the side-cost metric rather than in the vocabulary size.
        self.vocab_size = inner.vocab_size + max_rank + 1

    # --- encode -----------------------------------------------------------------------------------
    def side_pieces(self, text: str) -> list[str]:
        out = []
        for i, w in enumerate(_WORD.findall(text)):
            lw = w.lower()
            k = _key(lw)
            cands = self.table.get(k) or [k]   # unseen key: the key itself is the default spelling
            if w != lw and w != lw.capitalize():
                out.append(f"{SIDE}{i}={w}")   # mixed case: store literally, nothing else needed
                continue
            r = cands.index(lw) if lw in cands else None
            if r is None or r > self.max_rank:
                # unseen spelling: describe it as edits from the default spelling's key (closed vocabulary)
                out += [f"{SIDE}{i}{op}" for op in spelling_edits(k, lw)] or [f"{SIDE}{i}+@0"]  # spelled exactly as its key
            elif r > 0:
                out.append(f"{SIDE}{i}:{r}")
            if w != lw:
                out.append(f"{SIDE}{i}^")
        return out

    def encode(self, text: str) -> list[str]:
        return self.inner.encode(phonetic_key(text)) + self.side_pieces(text)

    @staticmethod
    def content_pieces(pieces: list[str]) -> list[str]:
        return [p for p in pieces if not p.startswith(SIDE)]

    # --- decode -----------------------------------------------------------------------------------
    def decode(self, pieces: list[str]) -> str:
        key_text = self.inner.decode(self.content_pieces(pieces))
        side: dict[int, dict] = defaultdict(dict)
        for p in pieces:
            m = _SIDE_PIECE.match(p) if p.startswith(SIDE) else None
            if not m:
                continue
            i, rank, lit, cap, op = m.groups()
            s = side[int(i)]
            if op is not None:
                s.setdefault("ops", []).append(op)
            elif rank is not None:
                s["rank"] = int(rank)
            elif lit is not None:
                s["lit"] = lit
            elif cap:
                s["cap"] = True
        counter = iter(range(10**9))

        def restore(m):
            i, k = next(counter), m.group()
            s = side.get(i, {})
            if "lit" in s:
                w = s["lit"]
            elif "ops" in s:
                w = apply_edits(k, s["ops"])
            else:
                cands = self.table.get(k) or [k]
                r = s.get("rank", 0)
                w = cands[r] if r < len(cands) else k
            return w.capitalize() if s.get("cap") else w

        return _KEYWORD.sub(restore, key_text)


@register("phonokey")
def build_phonokey(texts, vocab_size=1000, name=None, workdir=None, inner="spm_bpe", lexicon=None, **kw):
    """Lossless spelling-robust tokenizer: `inner` scheme trained on the phonetic key + a learned spelling table.
    inner="extend" (with base=tekken) gives phonokey v2: the content stream is an extended Mistral tokenizer."""
    name = name or f"phonokey-{vocab_size}"
    inner_tok = get(inner)([phonetic_key(t) for t in texts], vocab_size, name=f"{name}-inner", workdir=workdir, **kw)
    if lexicon and not Path(lexicon).is_absolute():
        lexicon = Path(__file__).resolve().parents[2] / lexicon
    return PhonoKeyTok(inner_tok, learn_spelling_table(texts, lexicon), name)
