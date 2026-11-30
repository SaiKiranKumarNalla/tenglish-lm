"""Open-source pretrained tokenizers, loaded with transformers.AutoTokenizer.

Only the tokenizer files are downloaded (tokenizer.json / spiece.model / vocab files and small configs),
never model weights. If a repo is gated, missing or the network is down, `build_hf_auto` raises
TokenizerUnavailable with a readable reason and the benchmark skips that tokenizer.
"""
from __future__ import annotations

from .base import BaseTokenizer, register


class TokenizerUnavailable(RuntimeError):
    """A pretrained tokenizer could not be loaded (gated repo, no network, missing dependency)."""


class HFPretrainedTok(BaseTokenizer):
    is_pretrained = True

    def __init__(self, tok, name, repo):
        self.tok, self.name, self.repo = tok, name, repo
        self.family = f"pretrained-{type(tok).__name__.replace('Tokenizer', '').replace('Fast', '').lower() or 'hf'}"
        self.vocab_size = len(tok)
        self.unk_token = tok.unk_token

    def encode(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        return self.tok.convert_ids_to_tokens(ids)

    def decode(self, pieces):
        ids = self.tok.convert_tokens_to_ids(pieces)
        out = self.tok.decode(ids, clean_up_tokenization_spaces=False)
        # Some WordPiece tokenizers (IndicBERT v2) ship without a decoder and leave "ent ##i": glue the pieces.
        return out.replace(" ##", "") if " ##" in out else out


def _reason(e: Exception) -> str:
    s = str(e)
    low = s.lower()
    if "gated" in low or "403" in low or "401" in low:
        return "gated repo (needs access / login on Hugging Face)"
    if "404" in low or "not found" in low or "is not a local folder" in low:
        return "repo or tokenizer files not found"
    if "connection" in low or "offline" in low or "resolve" in low or "timed out" in low:
        return "network unavailable"
    return f"{type(e).__name__}: {s.splitlines()[0][:140] if s else ''}"


@register("hf_auto")
def build_hf_auto(repo, name=None, **kw):
    """Load any Hugging Face tokenizer by repo id: one config line, no code."""
    try:
        from transformers import AutoTokenizer
    except ImportError as e:  # pragma: no cover
        raise TokenizerUnavailable(f"{repo}: transformers is not installed") from e
    try:
        tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False, **kw)
    except Exception as e:  # noqa: BLE001 - any loader failure means "skip this one"
        raise TokenizerUnavailable(f"{repo}: {_reason(e)}") from e
    return HFPretrainedTok(tok, name or repo.split("/")[-1], repo)


class _BytePieceTok(BaseTokenizer):
    """Byte-level BPE given as token ids. Each piece is the token's raw bytes shown one char per byte (latin-1), so
    pieces stay distinct and decode is exact: join the bytes and read them as UTF-8."""
    is_pretrained = True
    unk_token = None

    def _ids(self, text):
        raise NotImplementedError

    def _bytes(self, i) -> bytes:
        raise NotImplementedError

    def encode(self, text):
        return [self._bytes(i).decode("latin-1") for i in self._ids(text)]

    def decode(self, pieces):
        return b"".join(p.encode("latin-1") for p in pieces).decode("utf-8", errors="replace")


class TiktokenTok(_BytePieceTok):
    family = "pretrained-tiktoken"

    def __init__(self, enc, name, repo):
        self.enc, self.name, self.repo, self.vocab_size = enc, name, repo, enc.n_vocab

    def _ids(self, text):
        return self.enc.encode(text, disallowed_special=())

    def _bytes(self, i):
        return self.enc.decode_single_token_bytes(i)


@register("tiktoken")
def build_tiktoken(repo, name=None, **kw):
    """OpenAI encodings by name: cl100k_base (GPT-4), o200k_base (GPT-4o and later)."""
    try:
        import tiktoken
        return TiktokenTok(tiktoken.get_encoding(repo), name or repo, repo)
    except Exception as e:  # noqa: BLE001
        raise TokenizerUnavailable(f"{repo}: {_reason(e)}") from e


class TekkenTok(_BytePieceTok):
    family = "pretrained-tekken"

    def __init__(self, tok, name, repo):
        self.tok, self.name, self.repo = tok, name, repo
        self.vocab_size = tok.n_words

    def _ids(self, text):
        return self.tok.encode(text, bos=False, eos=False)

    def _bytes(self, i):
        return self.tok.id_to_byte_piece(i)


@register("tekken")
def build_tekken(repo="v3", name=None, **kw):
    """Mistral's Tekken tokenizer via mistral-common (repo = tokenizer version, e.g. v3 = Mistral NeMo / later)."""
    try:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
        tok = getattr(MistralTokenizer, repo)(is_tekken=True).instruct_tokenizer.tokenizer
        return TekkenTok(tok, name or f"tekken-{repo}", repo)
    except Exception as e:  # noqa: BLE001
        raise TokenizerUnavailable(f"tekken {repo}: {_reason(e)}") from e
