"""Text preprocessors that can wrap ANY tokenizer (see base.Preprocessed).

identity   the text as it is
lower      lowercase + Unicode NFKC + collapse whitespace
phonetic   the project's phonetic key (tlm.textnorm): yenti / enti -> enti, nuvvu / nuwwu -> nuvu
morph      the project's suffix splitter (tlm.textnorm): intlo -> int ##lo
phonetic+morph   both, phonetic first

They only change Latin letters; Telugu script passes through (apart from lowercasing, which does nothing to it).
"""
from __future__ import annotations

import re
from pathlib import Path
import unicodedata
from typing import Callable

from tlm.textnorm import morph_split, phonetic_key


class Preprocessor:
    def __init__(self, name: str, fn: Callable[[str], str], lossy: bool = False):
        self.name, self.fn, self.lossy = name, fn, lossy

    def __call__(self, text: str) -> str:
        return self.fn(text)

    def __repr__(self):
        return f"<Preprocessor {self.name}>"


def _lower(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


_PRE: dict[str, Preprocessor] = {}


def register_preprocessor(name: str, lossy: bool = False):
    def deco(fn):
        _PRE[name] = Preprocessor(name, fn, lossy)
        return fn
    return deco


register_preprocessor("identity")(lambda s: s)
register_preprocessor("lower")(_lower)
register_preprocessor("phonetic", lossy=True)(phonetic_key)
register_preprocessor("morph", lossy=True)(morph_split)
register_preprocessor("phonetic+morph", lossy=True)(lambda s: morph_split(phonetic_key(s)))


def get_preprocessor(name: str) -> Preprocessor:
    if name not in _PRE:
        raise KeyError(f"unknown preprocessor '{name}'. Known: {', '.join(_PRE)}")
    return _PRE[name]


def list_preprocessors() -> list[str]:
    return list(_PRE)


# --- S3: transliterate back to Telugu script ------------------------------------------------------------------
# Word map produced by bench/xlit_train.py (character transformer trained on the Dakshina lexicon, run on Colab).
# Every Latin word is replaced by its predicted Telugu spelling, English words included (the route has no language
# ID; that is the point of strategy S4). Words missing from the map are left as they are. Lossy.
XLIT_MAP = Path(__file__).resolve().parents[2] / "data" / "public" / "xlit" / "xlit_map.tsv"
_xlit: dict[str, str] | None = None


def _xlit_text(text: str) -> str:
    global _xlit
    if _xlit is None:
        _xlit = dict(l.rstrip("\n").split("\t", 1) for l in open(XLIT_MAP, encoding="utf-8")) if XLIT_MAP.exists() else {}
    return re.sub(r"[A-Za-z]+", lambda m: _xlit.get(m.group().lower(), m.group()), text)


register_preprocessor("xlit", lossy=True)(_xlit_text)
