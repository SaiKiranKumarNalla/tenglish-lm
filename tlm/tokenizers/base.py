"""The common tokenizer interface and the registry.

A tokenizer is anything with:
    name, family, vocab_size, is_pretrained, unk_token
    encode(text) -> list[str]        the pieces, as strings
    decode(pieces) -> str            optional; raise NotImplementedError if it cannot rebuild text

Every benchmark metric is computed from `encode` (and `decode` for the round-trip check), so a new
scheme only has to produce a list of string pieces.

Registry: `@register("name")` stores a builder function; `get("name")` returns it; `list_names()`
lists them. A *trainable* builder has the signature  builder(texts, vocab_size, **options)  and a
*pretrained* builder  builder(repo, **options).
"""
from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    name: str
    family: str          # e.g. "sentencepiece-bpe", "byte-level-bpe", "char", "pretrained-llama"
    vocab_size: int
    is_pretrained: bool
    unk_token: str | None

    def encode(self, text: str) -> list[str]: ...

    def decode(self, pieces: list[str]) -> str: ...


class BaseTokenizer:
    """Convenience base class with sensible defaults; subclasses fill in encode (and decode)."""
    name = "unnamed"
    family = "custom"
    vocab_size = 0
    is_pretrained = False
    unk_token: str | None = None

    def encode(self, text: str) -> list[str]:
        raise NotImplementedError

    def decode(self, pieces: list[str]) -> str:
        raise NotImplementedError("this tokenizer cannot rebuild text from pieces")

    def __repr__(self):
        return f"<{type(self).__name__} {self.name} vocab={self.vocab_size}>"


class Preprocessed(BaseTokenizer):
    """Any tokenizer + a text preprocessor applied before encoding. Decoding returns the
    PREPROCESSED text (a phonetic key cannot be undone), so round-trip is checked against `prep(x)`."""

    def __init__(self, inner: Tokenizer, pre):
        self.inner, self.pre = inner, pre
        self.name = inner.name if pre.name == "identity" else f"{inner.name}+{pre.name}"
        self.family = inner.family
        self.vocab_size = inner.vocab_size
        self.is_pretrained = inner.is_pretrained
        self.unk_token = inner.unk_token

    def prep(self, text: str) -> str:
        return self.pre(text)

    def encode(self, text: str) -> list[str]:
        return self.inner.encode(self.pre(text))

    def decode(self, pieces: list[str]) -> str:
        return self.inner.decode(pieces)

    def content_pieces(self, pieces: list[str]) -> list[str]:
        f = getattr(self.inner, "content_pieces", None)
        return f(pieces) if f else pieces


_REGISTRY: dict[str, Callable] = {}


def register(name: str):
    """Decorator: `@register("my_scheme")` on a builder function."""
    def deco(fn):
        if name in _REGISTRY:
            raise ValueError(f"tokenizer scheme '{name}' is already registered")
        _REGISTRY[name] = fn
        fn.registered_name = name
        return fn
    return deco


def get(name: str) -> Callable:
    if name not in _REGISTRY:
        raise KeyError(f"unknown tokenizer scheme '{name}'. Known: {', '.join(list_names())}")
    return _REGISTRY[name]


def list_names() -> list[str]:
    return sorted(_REGISTRY)
