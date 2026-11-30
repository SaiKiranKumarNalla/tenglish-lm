"""Tests for tlm.tokenizers (registry, preprocessors, trainable schemes, metrics, data modes).

    .venv/bin/python -m pytest tests/test_tokenizers.py -q
Pretrained-tokenizer tests are skipped when the Hugging Face hub cannot be reached.
"""
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tlm.tokenizers as T  # noqa: E402
from tlm.tokenizers.base import BaseTokenizer, Preprocessed, Tokenizer  # noqa: E402
from tlm.tokenizers.data import load_public  # noqa: E402
from tlm.tokenizers.metrics import consistency, renyi_efficiency, view_metrics  # noqa: E402
from tlm.tokenizers.trainable import aksharas  # noqa: E402

LATIN = ["enti ra intha late ayyindi", "nenu vachanu ra", "ee roju enti cheddam", "intha late enti ra",
         "yenti ra nuvvu cheppu", "nenu chesanu ra"] * 20
TELUGU = ["ఏంటి రా ఇంత లేట్ అయ్యింది", "నేను వచ్చాను రా", "ఈ రోజు ఏంటి చేద్దాం", "క్షమించండి నేను వెళ్తున్నాను"] * 20


class WordSplit(BaseTokenizer):
    """Hand-made tokenizer: one token per word, one per letter for the word 'abc'."""
    name, family, vocab_size = "words", "test", 8

    def encode(self, text):
        return [t for w in text.split() for t in (list(w) if w == "abc" else [w])]

    def decode(self, pieces):
        return " ".join(pieces)


# --- registry ------------------------------------------------------------------------------------
def test_registry_has_builtin_schemes():
    names = T.list_names()
    for n in ["spm_bpe", "spm_unigram", "hf_bpe", "wordpiece", "char", "byte", "akshara", "hf_auto"]:
        assert n in names
    assert T.get("char") is T.get("char")


def test_registry_unknown_and_duplicate():
    with pytest.raises(KeyError, match="unknown tokenizer scheme"):
        T.get("nope")
    with pytest.raises(ValueError):
        T.register("char")(lambda *a, **k: None)


def test_register_custom_scheme():
    @T.register("test_words_scheme")
    def build(texts=None, vocab_size=0, name=None, workdir=None, **kw):
        return WordSplit()

    assert "test_words_scheme" in T.list_names()
    assert isinstance(T.get("test_words_scheme")(), Tokenizer)


def test_config_instances():
    cfg = {"trainable": {"spm_bpe": {}, "char": {"vocab_sizes": None}}, "pretrained": {"gpt2": {"repo": "gpt2"}}}
    ids = [s["id"] for s in T.instances(cfg, [500, 1000])]
    assert ids == ["spm_bpe-500", "spm_bpe-1000", "char", "gpt2"]
    shipped = T.load_tokenizer_config()
    assert "gpt2" in shipped["pretrained"] and "spm_bpe" in shipped["trainable"]
    for spec in T.instances(shipped, [500]):
        T.get(spec["scheme"])  # every configured scheme is registered


# --- preprocessors -------------------------------------------------------------------------------
def test_preprocessors():
    assert T.get_preprocessor("identity")("Enti  Ra") == "Enti  Ra"
    assert T.get_preprocessor("lower")("  Enti   RA ") == "enti ra"
    ph = T.get_preprocessor("phonetic")
    assert ph("yenti intha") == ph("enti inta") == "enti inta"
    assert ph("nuvvu") == ph("nuwwu") == "nuvu"
    assert "##" in T.get_preprocessor("morph")("intlo")
    assert set(T.list_preprocessors()) >= {"identity", "lower", "phonetic", "morph", "phonetic+morph"}
    with pytest.raises(KeyError):
        T.get_preprocessor("nope")


def test_preprocessed_wraps_any_tokenizer():
    t = Preprocessed(WordSplit(), T.get_preprocessor("phonetic"))
    assert t.name == "words+phonetic"
    assert t.encode("Yenti") == ["enti"]
    assert t.prep("Yenti") == "enti"
    assert Preprocessed(WordSplit(), T.get_preprocessor("identity")).name == "words"


# --- trainable schemes ---------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", ["spm_bpe", "spm_unigram", "hf_bpe", "wordpiece"])
def test_vocab_schemes_train_and_roundtrip(scheme, tmp_path):
    size = 300 if scheme == "hf_bpe" else 120                  # byte-level BPE needs room for the 256 bytes
    tok = T.get(scheme)(LATIN, size, workdir=tmp_path)
    assert isinstance(tok, Tokenizer) and not tok.is_pretrained
    assert 0 < tok.vocab_size <= size + 8
    text = "enti ra intha late"
    pieces = tok.encode(text)
    assert pieces and all(isinstance(p, str) for p in pieces)
    assert tok.decode(pieces) == text
    # seen words should compress below one token per character
    assert len(pieces) < len(text.replace(" ", ""))


def test_hf_bpe_and_wordpiece_on_telugu(tmp_path):
    for scheme in ["hf_bpe", "wordpiece", "spm_bpe"]:
        tok = T.get(scheme)(TELUGU, 150, workdir=tmp_path)
        s = "ఏంటి రా ఇంత లేట్"
        assert tok.decode(tok.encode(s)) == s


def test_char_level():
    tok = T.get("char")(LATIN, 100)
    assert tok.encode("enti ra") == list("enti ra")
    assert tok.decode(tok.encode("enti ra")) == "enti ra"
    assert tok.encode("enti Z")[-1] == "<unk>"     # unseen character
    assert tok.vocab_size == len(set("".join(LATIN))) + 1


def test_byte_level():
    tok = T.get("byte")()
    assert tok.vocab_size == 256
    assert len(tok.encode("abc")) == 3
    assert len(tok.encode("క")) == 3                  # a Telugu letter is 3 UTF-8 bytes
    s = "ఏంటి ra!"
    assert tok.decode(tok.encode(s)) == s


def test_akshara_level():
    assert aksharas("క్షమించండి") == ["క్ష", "మిం", "చం", "డి"]
    assert aksharas("ఏంటి రా") == ["ఏం", "టి", " ", "రా"]
    tok = T.get("akshara")(TELUGU, 3000)
    s = "ఏంటి రా ఇంత"
    assert tok.decode(tok.encode(s)) == s
    assert tok.encode("ఏంటి") == ["ఏం", "టి"]


# --- metrics (hand-checked) ----------------------------------------------------------------------
def test_fertility_and_chars_per_token():
    m = view_metrics(WordSplit(), ["abc de", "fg"])          # tokens: a b c de | fg  -> 5 tokens, 3 words
    assert m["n_tokens"] == 5
    assert m["fertility"] == pytest.approx(5 / 3)
    assert m["chars_per_token"] == pytest.approx(8 / 5)
    assert m["roundtrip"] == pytest.approx(0.5)               # "abc" splits into letters and decodes as "a b c"
    assert m["vocab_util"] == pytest.approx(5 / 8)            # a b c de fg distinct of vocab 8


def test_fertility_uses_original_words_with_preprocessor():
    t = Preprocessed(WordSplit(), T.Preprocessor("split", lambda s: s.replace("x", "x y")))
    m = view_metrics(t, ["ax b"])                            # preprocessed "ax y b": 3 tokens for 2 ORIGINAL words
    assert m["fertility"] == pytest.approx(3 / 2)


def test_unk_rate():
    tok = T.get("char")(["abc"], 10)
    m = view_metrics(tok, ["abz"])                           # a b <unk>
    assert m["unk_rate"] == pytest.approx(1 / 3)
    assert view_metrics(T.get("byte")(), ["abz"])["unk_rate"] == 0.0


def test_consistency_identical_variants_is_one():
    assert consistency(WordSplit(), {"w": ["enti", "enti"], "v": ["ra", "ra"]}) == pytest.approx(1.0)


def test_consistency_hand_checked():
    char = T.get("char")(["entiy"], 100)
    # {e,n,t,i} vs {y,e,n,t,i}: overlap 4/5 ; identical pair -> 1.0 ; mean of the two words
    assert consistency(char, {"a": ["enti", "yenti"]}) == pytest.approx(0.8)
    assert consistency(char, {"a": ["enti", "yenti"], "b": ["ee", "ee"]}) == pytest.approx(0.9)
    assert consistency(WordSplit(), {"a": ["enti", "yenti"]}) == pytest.approx(0.0)   # whole words differ


def test_renyi_efficiency():
    assert renyi_efficiency(Counter({"a": 5, "b": 5}), 2) == pytest.approx(1.0)      # uniform over the whole vocab
    assert renyi_efficiency(Counter({"a": 5, "b": 5}), 4) == pytest.approx(0.5)      # uses 2 of 4 equally
    assert renyi_efficiency(Counter({"a": 10}), 4) == pytest.approx(0.0)             # a single token
    assert renyi_efficiency(Counter(), 4) is None


# --- data (public mode, no network needed) -------------------------------------------------------
def test_public_data_is_deterministic_and_disjoint():
    a, b = load_public({}), load_public({})
    assert a.test == b.test and a.train_latin == b.train_latin
    assert not set(a.train_te) & set(a.test["te"])
    assert 0.6 < len(a.train_te) / (len(a.train_te) + len(a.test["te"])) < 0.8
    assert set(a.test) == {"te", "canon", "noisy", "human"}
    assert len({len(v) for v in a.test.values()}) == 1


# --- pretrained (skipped offline / gated) --------------------------------------------------------
def _pretrained(repo):
    try:
        return T.get("hf_auto")(repo)
    except T.TokenizerUnavailable as e:
        pytest.skip(str(e))


def test_pretrained_gpt2():
    tok = _pretrained("gpt2")
    assert tok.is_pretrained and tok.vocab_size == 50257
    assert tok.decode(tok.encode("enti ra intha late")) == "enti ra intha late"
    assert len(tok.encode("ఏంటి")) > 4                                  # Telugu is expensive for English-centric BPE


def test_pretrained_unavailable_message():
    with pytest.raises(T.TokenizerUnavailable, match="this-repo-does-not-exist"):
        T.get("hf_auto")("this-repo-does-not-exist-xyz/nope")


# --- phonokey: lossless spelling-robust tokenizer ------------------------------------------------
def test_phonokey_edits_roundtrip():
    import random
    from tlm.tokenizers.phonokey import apply_edits, spelling_edits
    rng = random.Random(0)
    for _ in range(2000):
        k = "".join(rng.choice("aeiouktnrlvsmd") for _ in range(rng.randint(1, 9)))
        w = "".join(rng.choice("aeiouhktnrlvswmdy") for _ in range(rng.randint(1, 11)))
        assert apply_edits(k, spelling_edits(k, w)) == w


def test_phonokey_is_lossless_and_spelling_robust(tmp_path):
    from tlm.tokenizers import get
    train = ["yenti ra intha late", "enti ra inta late", "nuvvu ekkada unnav", "nuvu ekada unnavu"] * 5
    tok = get("phonokey")(train, 60, workdir=tmp_path)
    for s in ["Yenti ra intha late", "enti ra inta lete", "nuwwu intlo unnava", "yentiii BRO"]:
        assert tok.decode(tok.encode(s)) == s
    # every spelling of one word gives the same content stream
    variants = ["yenti", "enti", "yentii", "Yenti"]
    assert len({tuple(tok.content_pieces(tok.encode(v))) for v in variants}) == 1


def test_consistency_is_chance_corrected():
    from tlm.tokenizers.metrics import consistency_report
    char = T.get("char")(["abcdefghijklmnopqrstuvwxyz"], 100)
    # characters overlap a lot even between unrelated words: raw overlap is high, corrected must be lower
    v = {"w1": ["enti", "yenti"], "w2": ["nenu", "neenu"], "w3": ["ledu", "ledhu"], "w4": ["chala", "chaala"]}
    r = consistency_report(char, v)
    assert r["consistency"] > r["consistency_adj"] and r["consistency_chance"] > 0
    whole = consistency_report(WordSplit(), v)      # whole-word tokens: different spellings never overlap
    assert whole["consistency"] == 0 and whole["consistency_exact"] == 0
