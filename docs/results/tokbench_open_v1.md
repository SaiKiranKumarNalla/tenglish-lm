Mode: `open`. Data: {'source': 'IndicCMix te (MIT) + Dakshina te (CC BY-SA)', 'train_sentences': 94453, 'test_sentences': 2000, 'human_sentences': 2000, 'variant_words': 1500}. Spelling probes: 1500 words.

### Efficiency and robustness

Fertility = tokens per word (lower is better); consistency = chance-corrected token overlap between real spellings of one word (0 = no better than unrelated words, 1 = identical tokens); `-` = not applicable.

| tokenizer | preprocessing | vocab | English | Telugu script | code-mixed | Tenglish | human romanized | consistency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| byte | identity | 256 | - | 22.47 | - | 7.66 | 9.23 | 0.766 |
| byte | phonetic | 256 | - | - | - | 7.39 | 8.50 | 0.794 |
| char | identity | 199 | - | 8.25 | - | 7.65 | 9.23 | 0.766 |
| char | phonetic | 168 | - | - | - | 7.39 | 8.50 | 0.794 |
| spm_bpe-8000 | identity | 8,000 | - | 1.71 | - | 1.53 | 3.16 | 0.307 |
| spm_bpe-8000 | phonetic | 8,000 | - | - | - | 1.40 | 2.63 | 0.563 |
| spm_unigram-8000 | identity | 8,000 | - | 1.71 | - | 1.49 | 3.18 | 0.312 |
| spm_unigram-8000 | phonetic | 8,000 | - | - | - | 1.38 | 2.60 | 0.553 |
| deepseek-v3 | identity | 128,815 | 1.26 | 6.71 | 3.44 | 1.85 | 3.32 | 0.286 |
| deepseek-v3 | phonetic | 128,815 | - | - | - | 1.93 | 3.01 | 0.565 |
| gpt-4 | identity | 100,277 | 1.27 | 14.35 | 6.96 | 1.90 | 3.42 | 0.293 |
| gpt-4 | phonetic | 100,277 | - | - | - | 1.97 | 3.09 | 0.567 |
| gpt-4o | identity | 200,019 | 1.25 | 3.37 | 1.84 | 1.77 | 3.05 | 0.253 |
| gpt-4o | phonetic | 200,019 | - | - | - | 1.81 | 2.78 | 0.554 |
| indicbert-v2 | identity | 250,000 | 1.23 | 1.93 | 1.35 | 1.62 | 2.60 | 0.184 |
| indicbert-v2 | phonetic | 250,000 | - | - | - | 1.77 | 2.55 | 0.523 |
| muril | identity | 197,258 | 1.28 | 2.36 | 1.49 | 1.66 | 2.74 | 0.193 |
| muril | phonetic | 197,258 | - | - | - | 1.78 | 2.55 | 0.524 |
| qwen3 | identity | 151,669 | 1.29 | 12.67 | 6.18 | 1.92 | 3.44 | 0.293 |
| qwen3 | phonetic | 151,669 | - | - | - | 1.99 | 3.12 | 0.567 |
| sarvam-1 | identity | 68,096 | 1.56 | 2.52 | 1.76 | 2.42 | 4.21 | 0.377 |
| sarvam-1 | phonetic | 68,096 | - | - | - | 2.45 | 3.85 | 0.608 |
| spearindic | identity | 200,000 | 1.22 | 1.93 | 1.32 | 1.35 | 2.70 | 0.205 |
| spearindic | phonetic | 200,000 | - | - | - | 1.60 | 2.56 | 0.523 |
| tekken | identity | 131,072 | 1.34 | 4.11 | 2.30 | 1.92 | 3.35 | 0.300 |
| tekken | phonetic | 131,072 | - | - | - | 1.96 | 3.00 | 0.568 |

### Quality metrics, Tenglish (romanized code-mixed) view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| byte | identity | 1.00 | 0.0% | 100.0% | 37.1% | 0.493 | 0.00 |
| byte | phonetic | 1.04 | 0.0% | 100.0% | 26.6% | 0.483 | 0.00 |
| char | identity | 1.00 | 0.0% | 100.0% | 45.7% | 0.517 | 0.00 |
| char | phonetic | 1.04 | 0.0% | 100.0% | 37.5% | 0.522 | 0.00 |
| spm_bpe-8000 | identity | 5.00 | 0.0% | 100.0% | 80.5% | 0.532 | 0.00 |
| spm_bpe-8000 | phonetic | 5.47 | 0.0% | 100.0% | 75.4% | 0.515 | 0.00 |
| spm_unigram-8000 | identity | 5.14 | 0.0% | 100.0% | 78.2% | 0.518 | 0.00 |
| spm_unigram-8000 | phonetic | 5.57 | 0.0% | 100.0% | 74.0% | 0.507 | 0.00 |
| deepseek-v3 | identity | 4.13 | 0.0% | 100.0% | 6.1% | 0.413 | 0.00 |
| deepseek-v3 | phonetic | 3.97 | 0.0% | 100.0% | 4.8% | 0.415 | 0.00 |
| gpt-4 | identity | 4.04 | 0.0% | 100.0% | 7.6% | 0.425 | 0.00 |
| gpt-4 | phonetic | 3.89 | 0.0% | 100.0% | 6.0% | 0.426 | 0.00 |
| gpt-4o | identity | 4.33 | 0.0% | 100.0% | 4.1% | 0.398 | 0.00 |
| gpt-4o | phonetic | 4.23 | 0.0% | 100.0% | 3.4% | 0.398 | 0.00 |
| indicbert-v2 | identity | 4.72 | 0.0% | 23.8% | 3.4% | 0.368 | 0.00 |
| indicbert-v2 | phonetic | 4.32 | 0.0% | 23.8% | 2.5% | 0.384 | 0.00 |
| muril | identity | 4.60 | 0.0% | 74.3% | 4.1% | 0.387 | 0.00 |
| muril | phonetic | 4.29 | 0.0% | 74.3% | 3.0% | 0.396 | 0.00 |
| qwen3 | identity | 3.98 | 0.0% | 100.0% | 5.0% | 0.412 | 0.00 |
| qwen3 | phonetic | 3.85 | 0.0% | 100.0% | 3.9% | 0.412 | 0.00 |
| sarvam-1 | identity | 3.16 | 0.0% | 100.0% | 8.0% | 0.408 | 0.00 |
| sarvam-1 | phonetic | 3.12 | 0.0% | 100.0% | 5.7% | 0.404 | 0.00 |
| spearindic | identity | 5.68 | 0.0% | 100.0% | 4.4% | 0.373 | 0.00 |
| spearindic | phonetic | 4.79 | 0.0% | 100.0% | 3.1% | 0.390 | 0.00 |
| tekken | identity | 3.98 | 0.0% | 100.0% | 5.8% | 0.417 | 0.00 |
| tekken | phonetic | 3.91 | 0.0% | 100.0% | 4.6% | 0.417 | 0.00 |

### Quality metrics, human romanized view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| byte | identity | 1.00 | 0.0% | 100.0% | 35.9% | 0.424 | 0.00 |
| byte | phonetic | 1.09 | 0.0% | 100.0% | 25.4% | 0.434 | 0.00 |
| char | identity | 1.00 | 0.0% | 98.9% | 41.1% | 0.445 | 0.00 |
| char | phonetic | 1.09 | 0.0% | 98.9% | 32.1% | 0.470 | 0.00 |
| spm_bpe-8000 | identity | 2.92 | 0.0% | 99.8% | 41.5% | 0.579 | 0.00 |
| spm_bpe-8000 | phonetic | 3.51 | 0.0% | 99.8% | 41.6% | 0.582 | 0.00 |
| spm_unigram-8000 | identity | 2.90 | 0.0% | 99.8% | 35.6% | 0.551 | 0.00 |
| spm_unigram-8000 | phonetic | 3.55 | 0.0% | 99.8% | 38.4% | 0.560 | 0.00 |
| deepseek-v3 | identity | 2.78 | 0.0% | 100.0% | 3.8% | 0.448 | 0.00 |
| deepseek-v3 | phonetic | 3.07 | 0.0% | 100.0% | 3.0% | 0.434 | 0.00 |
| gpt-4 | identity | 2.70 | 0.0% | 100.0% | 4.6% | 0.442 | 0.00 |
| gpt-4 | phonetic | 2.98 | 0.0% | 100.0% | 3.7% | 0.427 | 0.00 |
| gpt-4o | identity | 3.02 | 0.0% | 100.0% | 3.0% | 0.442 | 0.00 |
| gpt-4o | phonetic | 3.32 | 0.0% | 100.0% | 2.4% | 0.430 | 0.00 |
| indicbert-v2 | identity | 3.54 | 0.0% | 16.8% | 3.1% | 0.387 | 0.00 |
| indicbert-v2 | phonetic | 3.62 | 0.0% | 16.8% | 2.2% | 0.380 | 0.00 |
| muril | identity | 3.36 | 0.0% | 83.5% | 3.2% | 0.399 | 0.00 |
| muril | phonetic | 3.62 | 0.0% | 83.5% | 2.4% | 0.402 | 0.00 |
| qwen3 | identity | 2.68 | 0.0% | 100.0% | 3.0% | 0.427 | 0.00 |
| qwen3 | phonetic | 2.96 | 0.0% | 100.0% | 2.4% | 0.413 | 0.00 |
| sarvam-1 | identity | 2.19 | 0.0% | 100.0% | 3.9% | 0.388 | 0.00 |
| sarvam-1 | phonetic | 2.40 | 0.0% | 100.0% | 3.0% | 0.381 | 0.00 |
| spearindic | identity | 3.41 | 0.0% | 100.0% | 3.0% | 0.410 | 0.00 |
| spearindic | phonetic | 3.60 | 0.0% | 100.0% | 2.2% | 0.413 | 0.00 |
| tekken | identity | 2.76 | 0.0% | 100.0% | 3.8% | 0.442 | 0.00 |
| tekken | phonetic | 3.08 | 0.0% | 100.0% | 3.1% | 0.430 | 0.00 |

### The Tenglish tax: same sentences, tokens relative to English

Premium = tokens(view) / tokens(English) on the same test sentences (Petrov et al. 2023). It is also the cost multiplier for per-token API pricing and the latency multiplier for generation. Context = how many English-equivalent sentences fit in a 128k-token window, relative to English (1.00 = same as English). The Tenglish view is a paraphrase, not word-for-word, so its premium is approximate.

| tokenizer | Telugu script premium | code-mixed premium | Tenglish premium | Telugu script context | code-mixed context | Tenglish context |
|---|---:|---:|---:|---:|---:|---:|
| indicbert-v2 | 1.54x | 1.08x | 1.29x | 0.65 | 0.93 | 0.78 |
| spearindic | 1.56x | 1.06x | 1.08x | 0.64 | 0.94 | 0.92 |
| sarvam-1 | 1.59x | 1.11x | 1.52x | 0.63 | 0.90 | 0.66 |
| muril | 1.82x | 1.14x | 1.27x | 0.55 | 0.87 | 0.79 |
| gpt-4o | 2.66x | 1.45x | 1.39x | 0.38 | 0.69 | 0.72 |
| tekken | 3.03x | 1.69x | 1.41x | 0.33 | 0.59 | 0.71 |
| deepseek-v3 | 5.26x | 2.69x | 1.44x | 0.19 | 0.37 | 0.69 |
| qwen3 | 9.67x | 4.70x | 1.46x | 0.10 | 0.21 | 0.69 |
| gpt-4 | 11.18x | 5.41x | 1.47x | 0.09 | 0.18 | 0.68 |

### Spelling robustness (real spelling variants, Dakshina lexicon)

| tokenizer | preprocessing | raw overlap | chance overlap | **corrected** | identical tokens | ms / 1k words |
|---|---|---:|---:|---:|---:|---:|
| byte | phonetic | 0.848 | 0.262 | **0.794** | 40.2% | 3.9 |
| char | phonetic | 0.848 | 0.262 | **0.794** | 40.2% | 2.5 |
| byte | identity | 0.828 | 0.264 | **0.766** | 0.0% | 1.7 |
| char | identity | 0.828 | 0.264 | **0.766** | 0.0% | 0.4 |
| sarvam-1 | phonetic | 0.618 | 0.026 | **0.608** | 40.2% | 5.2 |
| tekken | phonetic | 0.571 | 0.008 | **0.568** | 40.2% | 4.1 |
| qwen3 | phonetic | 0.571 | 0.010 | **0.567** | 40.2% | 6.2 |
| gpt-4 | phonetic | 0.571 | 0.010 | **0.567** | 40.2% | 3.2 |
| deepseek-v3 | phonetic | 0.568 | 0.008 | **0.565** | 40.2% | 5.9 |
| spm_bpe-8000 | phonetic | 0.565 | 0.004 | **0.563** | 40.2% | 3.1 |
| gpt-4o | phonetic | 0.557 | 0.006 | **0.554** | 40.2% | 2.5 |
| spm_unigram-8000 | phonetic | 0.556 | 0.007 | **0.553** | 40.2% | 2.1 |
| muril | phonetic | 0.526 | 0.004 | **0.524** | 40.2% | 5.5 |
| indicbert-v2 | phonetic | 0.526 | 0.006 | **0.523** | 40.2% | 4.6 |
| spearindic | phonetic | 0.525 | 0.005 | **0.523** | 40.2% | 5.9 |
| sarvam-1 | identity | 0.393 | 0.026 | **0.377** | 0.0% | 3.9 |
| spm_unigram-8000 | identity | 0.319 | 0.011 | **0.312** | 0.0% | 1.1 |
| spm_bpe-8000 | identity | 0.313 | 0.007 | **0.307** | 0.0% | 1.5 |
| tekken | identity | 0.306 | 0.009 | **0.300** | 0.0% | 3.5 |
| qwen3 | identity | 0.300 | 0.010 | **0.293** | 0.0% | 4.9 |
| gpt-4 | identity | 0.300 | 0.010 | **0.293** | 0.0% | 1.6 |
| deepseek-v3 | identity | 0.292 | 0.008 | **0.286** | 0.0% | 5.0 |
| gpt-4o | identity | 0.258 | 0.006 | **0.253** | 0.0% | 1.2 |
| spearindic | identity | 0.209 | 0.005 | **0.205** | 0.0% | 5.6 |
| muril | identity | 0.197 | 0.004 | **0.193** | 0.0% | 4.8 |
| indicbert-v2 | identity | 0.188 | 0.004 | **0.184** | 0.0% | 3.0 |

### Caveats

- **spearindic**: trained on IndicCMix: en/te/cm/tenglish views may be in its training data; trust only the human view
