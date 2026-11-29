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
