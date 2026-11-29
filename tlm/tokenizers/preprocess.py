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
