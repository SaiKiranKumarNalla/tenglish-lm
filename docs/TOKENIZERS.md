# Tokenizer benchmark: many ways to cut text into pieces, compared fairly

A language model never sees letters or words. It sees **tokens**: small pieces of text, each with a number. *How* the text is cut
into tokens changes how long the sequences are, how much the model must learn, and (for Telugu typed in English letters) whether
`enti`, `yenti` and `anti` look like the same word or three strangers.

This page explains the tokenizer benchmark (`bench/tokenizers.py`): one place where any tokenizer, including free pretrained ones,
can be plugged in and measured on the same text with the same yardsticks. The older Stage 2 experiments
(`stages/s2_tokenizer_study.py`, `stages/s2b_reference_tokenizers.py`) still work unchanged; this benchmark generalises them.

## The tokenizers

**Trained from scratch** (always trained on the training split only, never on the test text):

| Scheme (`id`) | In plain words |
|---|---|
| SentencePiece BPE (`spm_bpe`) | Start from single characters, keep gluing together the pair that appears most often, until the vocabulary is full. |
| SentencePiece Unigram (`spm_unigram`) | Start with a huge list of candidate pieces and keep throwing away the least useful ones. Can also pick different cuts for the same word. |
| Byte-level BPE (`hf_bpe`) | Same gluing idea, but on raw UTF-8 bytes (the GPT-2 way), so no character is ever unknown. |
| WordPiece (`wordpiece`) | The BERT way: split on spaces, then cut each word into the longest known pieces; pieces inside a word start with `##`. |
| Character (`char`) | One token per character. No training needed, very long sequences. |
| Byte (`byte`) | One token per byte. A Telugu letter is 3 bytes, so Telugu gets very long. |
| Akshara (`akshara`) | One token per Telugu syllable unit (a consonant with its vowel sign, with conjuncts like క్ష kept whole). Telugu script only. |

Each of the first four is trained at several **vocabulary sizes** (how many different pieces it may use).

**Pretrained, open-source** (only the small tokenizer files are downloaded, never the model weights):

GPT-2, sarvam-1, sarvam-2b, Qwen2.5, mT5, XLM-R, MuRIL, IndicBERT v2, BLOOM and Mistral-7B load without an account.
Llama 3.2 and Gemma 2 are listed too but are *gated* (you must accept their terms on Hugging Face); if you cannot access a repo it is
skipped with a clear message and the rest of the run continues.

**Preprocessors** can be put in front of any tokenizer:

| Preprocessor | What it does |
|---|---|
| `identity` | nothing |
| `lower` | lowercase, normalise Unicode, tidy spaces |
| `phonetic` | the project's phonetic key: `yenti`/`enti` become `enti`, `nuvvu`/`nuwwu` become `nuvu` (rules in `tlm/textnorm.py`) |
| `morph` | peel one common Telugu ending off a word (`intlo` becomes `int ##lo`) |
| `phonetic+morph` | both |

## What is measured

Four **text views**, so a tokenizer is tested on every way the same sentence can arrive:

| View | What it is |
|---|---|
| `te` | the Telugu script |
| `canon` | one fixed, tidy English-letter spelling made by `tlm/romanizer.py` |
| `noisy` | a random realistic English-letter spelling made by the same romanizer |
| `human` | what real people actually typed (Google's Dakshina sentences, `docs/eval/normalization_dakshina300.jsonl`) |

Metrics (counted per *original* word, so a preprocessor cannot hide extra tokens by splitting words):

| Metric | Meaning | Better |
|---|---|---|
| **Fertility** | tokens per word | lower: shorter sequences |
| **Characters per token** | how much text one token carries | higher |
| **Spelling consistency** | the project's definition: take frequent Telugu words, make up to 8 different English-letter spellings of each, and measure how much the token sets of two spellings overlap (average Jaccard overlap; 1.0 = identical tokens) | higher: more robust to spelling |
| **Unknown-token rate** | share of tokens that are the "I don't know this" token | lower |
| **Round-trip** | share of lines where `decode(encode(x))` gives back `x` (extra spaces ignored; for a preprocessor, compared with the preprocessed text) | higher |
| **Vocabulary used** | different tokens seen / vocabulary size | context-dependent: a low number means most of the vocabulary is spare weight for this text |
| **Renyi efficiency** | how evenly the vocabulary is used, `H_a(p) / log(vocab size)` with a = 2.5 (Zouhar et al., 2023). 1.0 is perfectly even, near 0 is "almost always the same token" | higher |

Two things to keep in mind when reading consistency: character-level and byte-level tokenizers score high almost for free (two spellings
share most *letters*), so read it together with fertility; and consistency is only defined for English-letter views.

## Results: public mode

Public mode needs nothing outside this repo: the 300 real sentences in `docs/eval/normalization_dakshina300.jsonl` are split
deterministically (a hash of the Telugu text) into 205 for training and 95 for testing. Training text for the romanized tokenizers is
the canonical spelling plus 12 random synthetic spellings of every training sentence, made with the project's own romanizer. The `human`
view is the 95 held-out people-typed sentences; it is never used for training. Trained at vocabulary 1,000 (the 500 and 2,000 runs are in
[docs/results/tokbench_public.md](results/tokbench_public.md)).

**Read this as a demo, not as the final answer.** Training on 205 sentences is tiny. Trained-tokenizer numbers will change a lot on the
full movie corpus, and a trained vocabulary can end up smaller than requested when the text runs out of useful pieces (the `vocab` column
shows the real size). The pretrained tokenizers do not depend on this, so their numbers are solid.

### Efficiency and robustness

| tokenizer | preprocessing | vocab | Telugu | canonical | noisy | human | consistency |
|---|---|---:|---:|---:|---:|---:|---:|
| akshara | identity | 723 | 4.49 | - | - | - | - |
| byte | identity | 256 | 21.51 | 9.70 | 9.25 | 9.19 | 0.858 |
| byte | phonetic | 256 | - | 8.66 | 8.60 | 8.47 | 0.890 |
| char | identity | 100 | 7.90 | 9.67 | 9.22 | 9.19 | 0.857 |
| char | phonetic | 49 | - | 8.63 | 8.57 | 8.47 | 0.890 |
| hf_bpe-1000 | identity | 1,000 | 6.10 | 3.88 | 3.87 | 3.92 | 0.395 |
| hf_bpe-1000 | phonetic | 1,000 | - | 3.51 | 3.55 | 3.53 | 0.703 |
| spm_bpe-1000 | identity | 1,000 | 3.66 | 3.70 | 3.71 | 3.80 | 0.368 |
| spm_bpe-1000 | phonetic | 1,000 | - | 3.37 | 3.42 | 3.44 | 0.679 |
| spm_unigram-1000 | identity | 799 | 4.58 | 4.72 | 4.64 | 4.73 | 0.503 |
| spm_unigram-1000 | phonetic | 1,000 | - | 4.15 | 4.22 | 4.24 | 0.714 |
| wordpiece-1000 | identity | 1,000 | 3.58 | 3.64 | 3.69 | 3.71 | 0.396 |
| wordpiece-1000 | phonetic | 1,000 | - | 3.36 | 3.41 | 3.39 | 0.685 |
| bloom | identity | 250,680 | 2.45 | 3.44 | 3.25 | 3.21 | 0.327 |
| bloom | phonetic | 250,680 | - | 2.94 | 2.92 | 2.85 | 0.642 |
| gpt2 | identity | 50,257 | 21.44 | 3.93 | 3.77 | 3.71 | 0.391 |
| gpt2 | phonetic | 50,257 | - | 3.48 | 3.47 | 3.37 | 0.684 |
| indicbert-v2 | identity | 250,000 | 2.06 | 2.81 | 2.81 | 2.66 | 0.236 |
| indicbert-v2 | phonetic | 250,000 | - | 2.64 | 2.67 | 2.59 | 0.615 |
| mistral-7b | identity | 32,000 | 13.43 | 3.99 | 3.81 | 3.75 | 0.389 |
| mistral-7b | phonetic | 32,000 | - | 3.49 | 3.49 | 3.39 | 0.685 |
| mt5 | identity | 250,100 | 3.10 | 3.23 | 3.06 | 3.05 | 0.247 |
| mt5 | phonetic | 250,100 | - | 2.76 | 2.76 | 2.69 | 0.583 |
| muril | identity | 197,258 | 2.23 | 2.95 | 2.85 | 2.72 | 0.242 |
| muril | phonetic | 197,258 | - | 2.58 | 2.63 | 2.53 | 0.614 |
| qwen2.5 | identity | 151,665 | 11.81 | 3.70 | 3.52 | 3.44 | 0.361 |
| qwen2.5 | phonetic | 151,665 | - | 3.21 | 3.20 | 3.11 | 0.671 |
| sarvam-1 | identity | 68,096 | 2.62 | 4.52 | 4.35 | 4.21 | 0.464 |
| sarvam-1 | phonetic | 68,096 | - | 3.99 | 3.99 | 3.85 | 0.716 |
| sarvam-2b | identity | 64,128 | 2.62 | 4.52 | 4.35 | 4.21 | 0.464 |
| sarvam-2b | phonetic | 64,128 | - | 3.99 | 3.99 | 3.85 | 0.716 |
| xlm-r | identity | 250,002 | 2.76 | 3.19 | 3.04 | 3.01 | 0.263 |
| xlm-r | phonetic | 250,002 | - | 2.76 | 2.76 | 2.69 | 0.610 |

![Fertility by tokenizer and view](plots/tokbench_public_fertility.png)

![Efficiency vs robustness](plots/tokbench_public_frontier.png)

### Quality metrics (human-typed view)

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) |
|---|---|---:|---:|---:|---:|---:|
| byte | identity | 1.00 | 0.0% | 100.0% | 16.0% | 0.423 |
| byte | phonetic | 1.09 | 0.0% | 100.0% | 15.6% | 0.435 |
| char | identity | 1.00 | 0.0% | 100.0% | 74.5% | 0.585 |
| char | phonetic | 1.09 | 0.0% | 100.0% | 81.6% | 0.619 |
| hf_bpe-1000 | identity | 2.35 | 0.0% | 100.0% | 49.8% | 0.711 |
| hf_bpe-1000 | phonetic | 2.60 | 0.0% | 100.0% | 46.6% | 0.700 |
| spm_bpe-1000 | identity | 2.42 | 0.0% | 100.0% | 54.4% | 0.720 |
| spm_bpe-1000 | phonetic | 2.67 | 0.0% | 100.0% | 50.5% | 0.708 |
| spm_unigram-1000 | identity | 1.95 | 0.0% | 100.0% | 31.5% | 0.559 |
| spm_unigram-1000 | phonetic | 2.17 | 0.0% | 100.0% | 34.2% | 0.555 |
| wordpiece-1000 | identity | 2.48 | 0.0% | 98.9% | 57.9% | 0.720 |
| wordpiece-1000 | phonetic | 2.71 | 0.0% | 98.9% | 55.1% | 0.715 |
| bloom | identity | 2.87 | 0.0% | 100.0% | 0.4% | 0.414 |
| bloom | phonetic | 3.23 | 0.0% | 100.0% | 0.3% | 0.404 |
| gpt2 | identity | 2.48 | 0.0% | 100.0% | 1.5% | 0.437 |
| gpt2 | phonetic | 2.73 | 0.0% | 100.0% | 1.3% | 0.423 |
| indicbert-v2 | identity | 3.45 | 0.0% | 23.2% | 0.4% | 0.380 |
| indicbert-v2 | phonetic | 3.55 | 0.0% | 23.2% | 0.4% | 0.372 |
| mistral-7b | identity | 2.45 | 0.0% | 100.0% | 2.2% | 0.461 |
| mistral-7b | phonetic | 2.71 | 0.0% | 100.0% | 2.0% | 0.448 |
| mt5 | identity | 3.01 | 0.0% | 100.0% | 0.4% | 0.324 |
| mt5 | phonetic | 3.41 | 0.0% | 100.0% | 0.4% | 0.336 |
| muril | identity | 3.38 | 0.0% | 81.1% | 0.5% | 0.393 |
| muril | phonetic | 3.63 | 0.0% | 81.1% | 0.4% | 0.392 |
| qwen2.5 | identity | 2.67 | 0.0% | 100.0% | 0.5% | 0.418 |
| qwen2.5 | phonetic | 2.95 | 0.0% | 100.0% | 0.5% | 0.410 |
| sarvam-1 | identity | 2.18 | 0.0% | 100.0% | 0.8% | 0.389 |
| sarvam-1 | phonetic | 2.39 | 0.0% | 100.0% | 0.8% | 0.381 |
| sarvam-2b | identity | 2.18 | 0.0% | 100.0% | 0.9% | 0.391 |
| sarvam-2b | phonetic | 2.39 | 0.0% | 100.0% | 0.8% | 0.383 |
| xlm-r | identity | 3.05 | 0.0% | 100.0% | 0.4% | 0.395 |
| xlm-r | phonetic | 3.42 | 0.0% | 100.0% | 0.3% | 0.401 |

![Renyi efficiency and round-trip](plots/tokbench_public_quality.png)

![Vocabulary-size trade-off](plots/tokbench_public_vocab_tradeoff.png)

### What the public-mode run shows

- **Telugu script is expensive for English-centric tokenizers.** GPT-2 needs about 21 tokens per Telugu word, Mistral about 13 and
  Qwen2.5 about 12, almost as bad as raw bytes (21.5). Tokenizers built with Indian languages in mind need 2 to 3 (IndicBERT v2 2.1, MuRIL
  2.2, BLOOM 2.5, sarvam 2.6, XLM-R 2.8, mT5 3.1). Akshara units give 4.5 with a vocabulary of only 723 pieces.
- **In English letters the gap mostly closes.** Every subword tokenizer needs roughly 3 to 4.5 tokens per word, because Latin letters
  are cheap everywhere. The multilingual models (IndicBERT, MuRIL, XLM-R, mT5) are best at 2.7 to 3.2 on human-typed text; character and
  byte level need about 9.
- **Spelling consistency is low for every plain tokenizer** (0.24 to 0.55 for the subword ones): different spellings of one word really do
  become different tokens, pretrained or not. Bigger vocabularies make it worse (see the vocabulary plot: fewer tokens, less overlap).
- **The phonetic key fixes this for any tokenizer.** Consistency jumps to 0.58 to 0.76 for every tokenizer in the table, with fewer tokens
  per word as a side effect, which supports the Stage 2 conclusion. Its price (different words sharing a key) is measured separately in
  `docs/results/s2_phonetic_collisions.md`.
- **Pretrained vocabularies are mostly idle on this text.** They use under 3% of their pieces, so their Renyi efficiency is 0.3 to 0.5,
  against about 0.7 for the small trained BPE/WordPiece tokenizers.
- **Round-trip is not always perfect.** The trained SentencePiece models drop invisible zero-width characters that appear in a few
  Telugu-derived lines; MuRIL and IndicBERT (BERT-style) lose spacing around punctuation by design.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python bench/tokenizers.py --data public                       # everything configured, ~1 minute
.venv/bin/python bench/tokenizers.py --data public --tokenizers spm_bpe,gpt2,sarvam-1 --preprocessors identity,phonetic,lower
.venv/bin/python bench/tokenizers.py --data public --views noisy,human --vocab-sizes 500,4000 --no-plots
.venv/bin/python -m pytest tests/test_tokenizers.py -q
```

`--tokenizers` accepts ids (`spm_bpe-1000`, `gpt2`), scheme names (`spm_bpe` means every size), or the groups `trainable` / `pretrained`.
Results are written to `docs/results/tokbench_<mode>.json` and `.md` and the plots to `docs/plots/tokbench_<mode>_*.png`
(use `--out-name` to keep several runs). Defaults live in `configs/bench.yaml`.

## Add your own tokenizer

**A pretrained one: one line.** Add it under `pretrained:` in `configs/tokenizers.yaml`:

```yaml
pretrained:
  my-model: {repo: some-org/some-model}
```

**A new scheme: one function and one config line.** Write a builder in `tlm/tokenizers/trainable.py` (or any module that is imported):

```python
from tlm.tokenizers import BaseTokenizer, register

class SpaceSplit(BaseTokenizer):
    family, is_pretrained, unk_token = "whitespace", False, None
    def __init__(self, name, texts):
        self.name = name
        self.vocab = {w for t in texts for w in t.split()}
        self.vocab_size = len(self.vocab)
    def encode(self, text):                 # the one required method: text -> list of string pieces
        return text.split()
    def decode(self, pieces):               # optional; enables the round-trip metric
        return " ".join(pieces)

@register("whitespace")
def build_whitespace(texts, vocab_size=0, name=None, workdir=None, **options):
    return SpaceSplit(name or "whitespace", texts)
```

```yaml
trainable:
  whitespace: {vocab_sizes: null}
```

A tokenizer is anything with `name`, `family`, `vocab_size`, `is_pretrained`, `unk_token`, `encode(text) -> list[str]` and (optionally)
`decode(pieces) -> str` (see `tlm/tokenizers/base.py`). A new preprocessor is `@register_preprocessor("name")` on a
`str -> str` function in `tlm/tokenizers/preprocess.py`; wrap any tokenizer with `Preprocessed(tokenizer, get_preprocessor("phonetic"))`.

## Corpus mode (the full movie corpus, run on Colab)

The movie corpus is private and not in this repo. Stage 1 turns it into `data/romanized/train.jsonl` and `test.jsonl`
(fields `te`, `canon`, `noisy`). Corpus mode trains on those and tests on the held-out movies; the `human` view still comes from the
Dakshina file in `docs/eval/`.

A ready-made notebook is in [`notebooks/tokenizer_bench_colab.ipynb`](../notebooks/tokenizer_bench_colab.ipynb). Or, in a Colab cell:

```bash
!git clone -b tokenizer-bench https://github.com/SaiKiranKumarNalla/tenglish-lm.git
%cd tenglish-lm
!pip install -q -r requirements.txt
# put data/romanized/train.jsonl and test.jsonl here (for example copy them from Google Drive):
from google.colab import drive; drive.mount("/content/drive")
!mkdir -p data/romanized && cp /content/drive/MyDrive/tenglish/romanized/{train,test}.jsonl data/romanized/
!python bench/tokenizers.py --data corpus
# optional: log in for the gated repos (Llama, Gemma): from huggingface_hub import login; login()
!cp docs/results/tokbench_corpus.* /content/drive/MyDrive/tenglish/
```

Corpus mode uses the larger vocabulary sizes in `configs/bench.yaml` (1k to 16k) and caps the training and test lines
(`max_train_lines`, `max_test_lines`) to keep it quick.

## Where the code is

```
tlm/tokenizers/
  base.py         Tokenizer interface, Preprocessed wrapper, registry (register / get / list_names)
  preprocess.py   identity, lower, phonetic, morph, phonetic+morph
  trainable.py    SentencePiece BPE/Unigram, byte-level BPE, WordPiece, char, byte, akshara
  pretrained.py   transformers.AutoTokenizer loader (skips gated / unavailable repos)
  data.py         public and corpus datasets, deterministic split
  metrics.py      fertility, chars/token, unk, round-trip, vocab use, Renyi, spelling consistency
  report.py       Markdown tables and plots
bench/tokenizers.py        the command-line benchmark
configs/tokenizers.yaml    every tokenizer (add lines here)
configs/bench.yaml         views, preprocessors, vocabulary sizes, data-mode settings
tests/test_tokenizers.py   pytest suite
```
