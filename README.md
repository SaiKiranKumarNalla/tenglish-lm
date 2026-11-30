# tenglish-lm: a tokenizer study for romanized Telugu

Many Telugu speakers type in English letters ("Tenglish"), and nobody spells the same way: `enti`, `yenti` and `anti` are
all ఏంటి ("what"). This repo measures how tokenizers, the first step of every language model, cope with that.

It compares 17 tokenizers (7 schemes trained here, 10 open-source ones from public models) on four views of the same
sentences: Telugu script, a canonical romanization, synthetic noisy spellings, and real human typing. Any tokenizer can be
wrapped with a text preprocessor, including this project's **phonetic key**, to see what spelling normalization buys.

> Research and learning project. Not a product, not linked to any company named here. The movie corpus and trained
> language models are private; everything needed for the public benchmark is in the repo.

![Tokens per word against spelling consistency](docs/plots/tokbench_public_frontier.png)

## Questions

1. How many tokens does each tokenizer spend on a Telugu word, in Telugu script and in English letters?
2. When the same word is spelled differently, does the tokenizer still produce the same tokens? (spelling consistency)
3. Does normalizing spellings before tokenizing (the phonetic key) help, and what does it cost?
4. Does a small tokenizer trained on Tenglish beat large multilingual ones?

## What is new here

- **A spelling-consistency metric.** For each test word, the benchmark generates realistic spelling variants with a romanizer
  calibrated on real typing ([tlm/romanizer.py](tlm/romanizer.py)) and scores how much the token sequences overlap. Standard
  tokenizer metrics (fertility, compression) ignore this, and it is the main problem for romanized Indian languages.
- **The phonetic key as a pluggable preprocessor.** A few rules (`th`→`t`, `aa`→`a`, `w`→`v`, doubled letters made single, `ye` at the start becomes `e`) that
  collapse spelling variants before any tokenizer sees them ([tlm/textnorm.py](tlm/textnorm.py)). It can wrap any trained or
  pretrained tokenizer.
- **One benchmark for trained and pretrained tokenizers,** on the same four views, with a registry so a new scheme is one
  function ([docs/TOKENIZERS.md](docs/TOKENIZERS.md)).

- **phonokey, a lossless spelling-robust tokenizer.** The phonetic key is lossy (on real typing it changes half the words
  and only 10 of 95 sentences can be rebuilt). phonokey splits tokens into a *content* stream (the key, identical for every
  spelling) and a sparse *side* stream of spelling edits, so it keeps the key's robustness **and** rebuilds the exact text.
  See [docs/PHONOKEY.md](docs/PHONOKEY.md).

## Results so far (public data)

From [docs/results/tokbench_public.md](docs/results/tokbench_public.md): 300 real romanized sentences (Dakshina), 205 for
training and 95 for testing. Fertility is tokens per word on real human typing; consistency is token overlap between spellings
of one word (1.0 = always identical tokens).

| tokenizer | vocab | Telugu script | Tenglish | Tenglish + phonetic key | consistency | + phonetic key |
|---|---:|---:|---:|---:|---:|---:|
| gpt2 | 50k | 21.4 | 3.71 | 3.37 | 0.39 | 0.68 |
| qwen2.5 | 152k | 11.8 | 3.44 | 3.11 | 0.36 | 0.67 |
| sarvam-1 | 68k | 2.6 | 4.21 | 3.85 | 0.46 | 0.72 |
| muril | 197k | 2.2 | 2.72 | 2.53 | 0.24 | 0.61 |
| indicbert-v2 | 250k | 2.1 | 2.66 | 2.59 | 0.24 | 0.62 |
| spm_bpe (trained here) | 1k | 3.7 | 3.80 | 3.44 | 0.37 | 0.68 |
| wordpiece (trained here) | 2k | 3.3 | 3.43 | 3.13 | 0.36 | 0.67 |

What it shows:

- English-centric tokenizers spend 12 to 21 tokens on a Telugu-script word; Indic ones spend 2 to 3. In English letters the gap
  closes: everyone spends about 3 to 4.
- Every tokenizer is spelling-fragile: on raw text, two spellings of one word share only 24% to 55% of their subword tokens. Big Indic
  vocabularies are the most fragile, because they memorise one spelling as a whole token.
- The phonetic key nearly doubles consistency for every tokenizer and also cuts tokens per word by about 10%.
- A 1k to 2k vocabulary trained on 205 sentences already matches GPT-2 on Tenglish. These trained numbers are a demo; the run
  on the full 76-film corpus is next.

**Lossless and robust (phonokey)**, human typing view, from [docs/PHONOKEY.md](docs/PHONOKEY.md):

| tokenizer | tokens/word | consistency | exact text back |
|---|---:|---:|---:|
| spm_bpe-1000 | 3.80 | 0.37 | 100% |
| spm_bpe-1000 + phonetic key | 3.44 | 0.68 | 11% |
| **phonokey-1000** | 4.12 | **0.68** | **100%** |

Robust like the key, lossless like raw BPE, for about 8% more tokens.

More: [quality metrics](docs/results/tokbench_public.md) (chars per token, unknown tokens, round-trip, vocabulary use, Rényi
efficiency) and plots in [docs/plots/](docs/plots/).

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python bench/tokenizers.py --data public          # the full benchmark, a few minutes on a laptop
python bench/playground.py                        # live playground at http://localhost:8765
python -m pytest tests/test_tokenizers.py
```

The **playground** splits whatever you type with every tokenizer as you type. Type Telugu script and it also makes six realistic
romanized spellings and counts how many distinct token sequences each tokenizer gives them (1 is perfectly robust).

On the private corpus (Colab: [notebooks/tokenizer_bench_colab.ipynb](notebooks/tokenizer_bench_colab.ipynb)):

```bash
python bench/tokenizers.py --data corpus          # needs data/romanized/{train,test}.jsonl
python bench/playground.py --mode corpus
```

## Repo map

| path | what |
|---|---|
| [tlm/tokenizers/](tlm/tokenizers/) | registry, trained and pretrained tokenizers, preprocessors, metrics, report |
| [tlm/tokenizers/phonokey.py](tlm/tokenizers/phonokey.py) | phonokey: lossless spelling-robust tokenizer ([docs](docs/PHONOKEY.md)) |
| [bench/tokenizers.py](bench/tokenizers.py) | the benchmark (any tokenizers x preprocessors x views) |
| [bench/playground.py](bench/playground.py) | live local playground |
| [configs/](configs/) | which tokenizers, vocabulary sizes and views to run |
| [tlm/romanizer.py](tlm/romanizer.py), [tlm/textnorm.py](tlm/textnorm.py) | spelling-variant generator and phonetic key |
| [docs/TOKENIZERS.md](docs/TOKENIZERS.md) | metrics, data modes, how to add a tokenizer |
| [docs/PIPELINE.md](docs/PIPELINE.md) | the original project: Tenglish normalizer and reply model built on this data |

## Next

1. Run the benchmark on the full movie corpus and replace the demo numbers for the trained tokenizers.
2. Look at what the phonetic key still misses. In the playground, six spellings of one sentence still give three different keys
   (`ayyindy`, `ayyimdi`), so the rules need extending, ideally learned from the calibration data instead of written by hand.
3. ~~Build a lossless spelling-robust tokenizer~~ done: [phonokey](docs/PHONOKEY.md). Next for it: measure side cost in bits,
   interleave side pieces to drop position indices, and learn the spelling table from the full corpus.
4. Check that better consistency gives a better model: train the same small model with each tokenizer and compare.

## Author

Sai Kiran Kumar Nalla · [portfolio](https://saikirankumarnalla.github.io) ·
[LinkedIn](https://www.linkedin.com/in/sai-kiran-kumar-nalla-3a325314a/)
