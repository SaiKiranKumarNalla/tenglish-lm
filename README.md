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
  and only 10 of 95 sentences can be rebuilt). `phonokey` splits tokens into a *content* stream (the key, identical for every
  spelling) and a sparse *side* stream of spelling edits (with an optional Dakshina lexicon table), so it keeps the key's
  robustness **and** rebuilds the exact text. See [docs/PHONOKEY.md](docs/PHONOKEY.md).
- **Continued-BPE vocabulary extension & transliteration baseline.** Appends high-frequency Tenglish merges to pretrained
  tokenizers (`tlm/tokenizers/extend.py`, preserving all existing IDs and 100% lossless round-trip) and benchmarks against a
  character transformer Roman-to-Telugu transliteration baseline (`bench/xlit_train.py`).

## Results so far (open data: IndicCMix + Dakshina)

Across 2,000 held-out IndicCMix Telugu sentences (English / Telugu script / code-mixed / Tenglish), 2,000 Dakshina
human-romanized sentences, and 1,500 real spelling-variant words
([frontier benchmark](docs/OPEN_BENCHMARK.md), [extension results](docs/results/tokbench_open_s6.md),
[phonokey v2](docs/results/tokbench_open_pk2.md)):

### 1. Pretrained & extended tokenizers (`human` Dakshina typing)

| tokenizer | vocab | Telugu script (rel. EN) | Tenglish (tok/word) | human typing (tok/word) | consistency | exact round-trip |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4o (`o200k`) | 200k | 2.7× | 1.77 | 3.05 | 0.25 | 100% |
| Mistral `tekken` | 131k | 3.0× | 1.92 | 3.35 | 0.30 | 100% |
| `sarvam-1` | 68k | 1.6× | 2.42 | 4.21 | 0.38 | 100% |
| `ext_o200k-16000` (ours) | 216k | — | 1.25 | **2.41** | 0.22 | 100% |
| `ext_tekken-16000` (ours) | 147k | — | 1.29 | **2.51** | 0.25 | 100% |
| `pk_tekken_lex-16000` (phonokey v2) | 147k | — | 1.50 | 2.82 | **0.53** | 100% |

- **The token tax is real, and romanizing shifts the bottleneck.** GPT-4 pays 11.2× tokens on Telugu script vs 1.5× on Tenglish;
  `sarvam-1` leads on Telugu script (1.6×) but is the most expensive on human-typed Tenglish (4.21 tok/word).
- **Continued-BPE vocabulary extension** cuts Mistral `tekken` human-typing fertility from 3.35 → **2.51 tok/word** (+16k tokens,
  100% lossless) and `gpt-4o` from 3.05 → **2.41 tok/word**, without altering base token IDs or Telugu script.
- **`phonokey` v2** combines extended `tekken` with a lexicon-backed side channel: **2.82 tok/word**, **0.53** spelling consistency,
  and **100%** exact round-trip recovery (outperforming base `tekken` and `sarvam-1` on all three metrics).

### 2. Downstream small-LM test (25M GPT, 10 epochs, open data)

Training the same 6-layer GPT from scratch (`bench/lm_prep.py`, `bench/lm_train.py`, [results](docs/results/phase3/lm_results.json))
shows bits per **original** character (BPC, lower is better) on held-out text:

| tokenizer | params | Tenglish BPC | human-typing BPC |
|---|---:|---:|---:|
| `spm_bpe-16k` | 16.8M | 1.17 | **3.17** |
| `sarvam-1` | 15.2M | 1.17 | 3.32 |
| `tekken+16k` | 27.8M | 1.18 | 3.35 |
| `tekken` | 22.0M | **1.16** | 3.36 |
| `gpt-4o` | 24.9M | 1.17 | 3.39 |
| `phonokey-v2` | 30.2M | 1.30 | 4.04 |

Standard subword tokenizers converge to nearly identical downstream BPC despite large fertility differences, whereas `phonokey-v2`
pays a predictability penalty from its explicit side-stream edit tokens.

![Tokens per word against spelling consistency](docs/plots/tokbench_public_frontier.png)

More: [open-data frontier study](docs/OPEN_BENCHMARK.md), [public-mode breakdown](docs/results/tokbench_public.md),
and plots in [docs/plots/](docs/plots/).

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python bench/tokenizers.py --data public          # the full benchmark, a few minutes on a laptop
python bench/tokenizers.py --data open            # IndicCMix + Dakshina open-data benchmark
python bench/playground.py                        # live playground at http://localhost:8765
python bench/lm_prep.py && python bench/lm_train.py data/public/lm out_lm   # small-LM BPC check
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
| [tlm/tokenizers/](tlm/tokenizers/) | registry, trained & pretrained tokenizers, continued BPE (`extend.py`), `phonokey.py`, metrics, report |
| [bench/tokenizers.py](bench/tokenizers.py) | the benchmark CLI (tokenizers × preprocessors × views) |
| [bench/lm_prep.py](bench/lm_prep.py), [bench/lm_train.py](bench/lm_train.py) | downstream small-LM BPC evaluation across lossless tokenizers |
| [bench/xlit_train.py](bench/xlit_train.py), [bench/playground.py](bench/playground.py) | Roman-to-Telugu transliteration baseline and live local playground |
| [configs/](configs/) | which tokenizers, vocabulary sizes and views to run |
| [tlm/romanizer.py](tlm/romanizer.py), [tlm/textnorm.py](tlm/textnorm.py) | spelling-variant generator and phonetic key |
| [docs/TOKENIZERS.md](docs/TOKENIZERS.md) | metrics, data modes, how to add a tokenizer |
| [docs/OPEN_BENCHMARK.md](docs/OPEN_BENCHMARK.md) | open-data frontier tokenizer findings |
| [docs/PIPELINE.md](docs/PIPELINE.md) | the original project: Tenglish normalizer and reply model built on this data |

## Next

1. Learn phonetic-key normalization rules directly from the calibration lexicon instead of hand-written rules.
2. Interleave `phonokey` side pieces inline or predict them via a dedicated side head to remove the index overhead in LM training.
3. Evaluate extended vocabularies on the full movie corpus once data export is ready.

## Author

Sai Kiran Kumar Nalla · [portfolio](https://saikirankumarnalla.github.io) ·
[LinkedIn](https://www.linkedin.com/in/sai-kiran-kumar-nalla-3a325314a/)
