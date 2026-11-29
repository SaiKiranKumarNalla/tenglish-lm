"""Tokenizers that are trained from scratch on the TRAIN split only.

Every builder has the signature  builder(texts, vocab_size, name=None, workdir=None, **options)
and returns an object with the Tokenizer interface (see base.py).

To add a scheme: write one function like the ones below, decorate it with @register("my_name"),
and add one line under `trainable:` in configs/tokenizers.yaml.
"""
from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import regex

from .base import BaseTokenizer, register

VIRAMA = "్"  # Telugu virama: joins consonants into a conjunct (క + ్ + ష = క్ష)


def _clean(texts):
    return [t.replace("\n", " ") for t in texts if t and t.strip()]


def _workdir(workdir) -> Path:
    if workdir:
        Path(workdir).mkdir(parents=True, exist_ok=True)
        return Path(workdir)
    return Path(tempfile.mkdtemp(prefix="tokbench_"))


# --- SentencePiece (BPE and Unigram) -----------------------------------------------------------
class SentencePieceTok(BaseTokenizer):
    is_pretrained = False

    def __init__(self, sp, name, family):
        self.sp, self.name, self.family = sp, name, family
        self.vocab_size = sp.get_piece_size()
        self.unk_token = sp.id_to_piece(sp.unk_id())

    def encode(self, text):
        return self.sp.encode(text, out_type=str)

    def decode(self, pieces):
        return self.sp.decode_pieces(pieces)


def _spm(kind, texts, vocab_size, name, workdir, **kw):
    import sentencepiece as spm
    d = _workdir(workdir)
    src = d / f"{name}.txt"
    src.write_text("\n".join(_clean(texts)), encoding="utf-8")
    prefix = d / name
    spm.SentencePieceTrainer.train(
        input=str(src), model_prefix=str(prefix), vocab_size=vocab_size, model_type=kind,
        character_coverage=1.0, num_threads=kw.get("num_threads", 4), hard_vocab_limit=False, minloglevel=2)
    sp = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
    return SentencePieceTok(sp, name, f"sentencepiece-{kind}")


@register("spm_bpe")
def build_spm_bpe(texts, vocab_size=4000, name=None, workdir=None, **kw):
    """SentencePiece BPE: start from characters, repeatedly merge the most frequent neighbouring pair."""
    return _spm("bpe", texts, vocab_size, name or f"spm_bpe-{vocab_size}", workdir, **kw)


@register("spm_unigram")
def build_spm_unigram(texts, vocab_size=4000, name=None, workdir=None, **kw):
    """SentencePiece Unigram: start with a huge vocabulary, keep pruning the least useful pieces."""
    return _spm("unigram", texts, vocab_size, name or f"spm_unigram-{vocab_size}", workdir, **kw)


# --- Hugging Face `tokenizers` (byte-level BPE and WordPiece) ----------------------------------
class HFTokenizersTok(BaseTokenizer):
    is_pretrained = False

    def __init__(self, tk, name, family, unk_token=None):
        self.tk, self.name, self.family, self.unk_token = tk, name, family, unk_token
        self.vocab_size = tk.get_vocab_size()

    def encode(self, text):
        return self.tk.encode(text).tokens

    def decode(self, pieces):
        return self.tk.decode([self.tk.token_to_id(p) for p in pieces], skip_special_tokens=False)


@register("hf_bpe")
def build_hf_bpe(texts, vocab_size=4000, name=None, workdir=None, **kw):
    """Byte-level BPE (the GPT-2 style): works on UTF-8 bytes, so it can never hit an unknown character."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             special_tokens=[], show_progress=False)
    tk.train_from_iterator(_clean(texts), tr)
    return HFTokenizersTok(tk, name or f"hf_bpe-{vocab_size}", "byte-level-bpe")


@register("wordpiece")
def build_wordpiece(texts, vocab_size=4000, name=None, workdir=None, **kw):
    """WordPiece (the BERT style): split on spaces, then greedy longest-match with ## continuation pieces."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.decoder = decoders.WordPiece(prefix="##", cleanup=False)
    tr = trainers.WordPieceTrainer(vocab_size=vocab_size, special_tokens=["[UNK]"], limit_alphabet=5000,
                                   continuing_subword_prefix="##", show_progress=False)
    tk.train_from_iterator(_clean(texts), tr)
    return HFTokenizersTok(tk, name or f"wordpiece-{vocab_size}", "wordpiece", unk_token="[UNK]")


# --- Character, byte and akshara level (no merging) --------------------------------------------
class VocabSplitTok(BaseTokenizer):
    """Splits text with `split`, keeps the `vocab_size - 1` most frequent train units, rest become <unk>."""
    is_pretrained = False
    unk_token = "<unk>"

    def __init__(self, split, texts, vocab_size, name, family):
        self.split, self.name, self.family = split, name, family
        counts = Counter(u for t in texts for u in split(t))
        self.vocab = {u for u, _ in counts.most_common(max(vocab_size - 1, 1))}
        self.vocab_size = len(self.vocab) + 1

    def encode(self, text):
        return [u if u in self.vocab else self.unk_token for u in self.split(text)]

    def decode(self, pieces):
        return "".join(pieces)


@register("char")
def build_char(texts, vocab_size=10_000, name=None, workdir=None, **kw):
    """One token per Unicode character (spaces count as tokens). `vocab_size` is only a cap."""
    return VocabSplitTok(list, texts, vocab_size, name or "char", "char")


class ByteTok(BaseTokenizer):
    is_pretrained = False
    family = "byte"
    vocab_size = 256
    unk_token = None

    def __init__(self, name="byte"):
        self.name = name

    def encode(self, text):
        return [f"<0x{b:02X}>" for b in text.encode("utf-8")]

    def decode(self, pieces):
        return bytes(int(p[3:5], 16) for p in pieces).decode("utf-8", errors="replace")


@register("byte")
def build_byte(texts=None, vocab_size=256, name=None, workdir=None, **kw):
    """One token per UTF-8 byte. Nothing to train; a Telugu letter costs 3 bytes."""
    return ByteTok(name or "byte")


def aksharas(text: str) -> list[str]:
    """Split into extended grapheme clusters, then glue conjuncts (cluster ending in virama + next cluster)."""
    out = []
    for g in regex.findall(r"\X", text):
        if out and out[-1].endswith(VIRAMA) and "క" <= g[0] <= "హ":
            out[-1] += g
        else:
            out.append(g)
    return out


@register("akshara")
def build_akshara(texts, vocab_size=3000, name=None, workdir=None, **kw):
    """One token per akshara (Telugu syllable unit: consonant + vowel sign, conjuncts kept whole).
    Meant for Telugu script; on Latin text it behaves like the character tokenizer."""
    return VocabSplitTok(aksharas, texts, vocab_size, name or f"akshara-{vocab_size}", "akshara")
