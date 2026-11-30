Mode: `open`. Data: {'source': 'IndicCMix te (MIT) + Dakshina te (CC BY-SA)', 'train_sentences': 94453, 'test_sentences': 2000, 'human_sentences': 2000, 'variant_words': 1500}. Spelling probes: 1500 words.

### Efficiency and robustness

Fertility = tokens per word (lower is better); consistency = chance-corrected token overlap between real spellings of one word (0 = no better than unrelated words, 1 = identical tokens); `-` = not applicable.

| tokenizer | preprocessing | vocab | Tenglish | human romanized | consistency |
|---|---|---:|---:|---:|---:|
| deepseek-v3 | identity | 128,815 | 1.85 | 3.32 | 0.286 |
| deepseek-v3 | phonetic | 128,815 | 1.93 | 3.01 | 0.565 |
| deepseek-v3 | xlit | 128,815 | 6.10 | 6.08 | 0.755 |
| gpt-4 | identity | 100,277 | 1.90 | 3.42 | 0.293 |
| gpt-4 | phonetic | 100,277 | 1.97 | 3.09 | 0.567 |
| gpt-4 | xlit | 100,277 | 13.20 | 13.69 | 0.815 |
| gpt-4o | identity | 200,019 | 1.77 | 3.05 | 0.253 |
| gpt-4o | phonetic | 200,019 | 1.81 | 2.78 | 0.554 |
| gpt-4o | xlit | 200,019 | 3.25 | 3.38 | 0.681 |
| indicbert-v2 | identity | 250,000 | 1.62 | 2.60 | 0.184 |
| indicbert-v2 | phonetic | 250,000 | 1.77 | 2.55 | 0.523 |
| indicbert-v2 | xlit | 250,000 | 2.12 | 2.05 | 0.546 |
| muril | identity | 197,258 | 1.66 | 2.74 | 0.193 |
| muril | phonetic | 197,258 | 1.78 | 2.55 | 0.524 |
| muril | xlit | 197,258 | 2.52 | 2.30 | 0.579 |
| qwen3 | identity | 151,669 | 1.92 | 3.44 | 0.293 |
| qwen3 | phonetic | 151,669 | 1.99 | 3.12 | 0.567 |
| qwen3 | xlit | 151,669 | 11.69 | 11.67 | 0.810 |
| sarvam-1 | identity | 68,096 | 2.42 | 4.21 | 0.377 |
| sarvam-1 | phonetic | 68,096 | 2.45 | 3.85 | 0.608 |
| sarvam-1 | xlit | 68,096 | 2.49 | 2.59 | 0.596 |
| spearindic | identity | 200,000 | 1.35 | 2.70 | 0.205 |
| spearindic | phonetic | 200,000 | 1.60 | 2.56 | 0.523 |
| spearindic | xlit | 200,000 | 2.17 | 2.16 | 0.555 |
| tekken | identity | 131,072 | 1.92 | 3.35 | 0.300 |
| tekken | phonetic | 131,072 | 1.96 | 3.00 | 0.568 |
| tekken | xlit | 131,072 | 3.83 | 3.93 | 0.692 |

### Quality metrics, Tenglish (romanized code-mixed) view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| deepseek-v3 | identity | 4.13 | 0.0% | 100.0% | 6.1% | 0.413 | 0.00 |
| deepseek-v3 | phonetic | 3.97 | 0.0% | 100.0% | 4.8% | 0.415 | 0.00 |
| deepseek-v3 | xlit | 1.26 | 0.0% | 100.0% | 0.3% | 0.319 | 0.00 |
| gpt-4 | identity | 4.04 | 0.0% | 100.0% | 7.6% | 0.425 | 0.00 |
| gpt-4 | phonetic | 3.89 | 0.0% | 100.0% | 6.0% | 0.426 | 0.00 |
| gpt-4 | xlit | 0.58 | 0.0% | 100.0% | 0.2% | 0.171 | 0.00 |
| gpt-4o | identity | 4.33 | 0.0% | 100.0% | 4.1% | 0.398 | 0.00 |
| gpt-4o | phonetic | 4.23 | 0.0% | 100.0% | 3.4% | 0.398 | 0.00 |
| gpt-4o | xlit | 2.36 | 0.0% | 100.0% | 0.7% | 0.415 | 0.00 |
| indicbert-v2 | identity | 4.72 | 0.0% | 23.8% | 3.4% | 0.368 | 0.00 |
| indicbert-v2 | phonetic | 4.32 | 0.0% | 23.8% | 2.5% | 0.384 | 0.00 |
| indicbert-v2 | xlit | 3.61 | 0.0% | 23.8% | 1.9% | 0.390 | 0.00 |
| muril | identity | 4.60 | 0.0% | 74.3% | 4.1% | 0.387 | 0.00 |
| muril | phonetic | 4.29 | 0.0% | 74.3% | 3.0% | 0.396 | 0.00 |
| muril | xlit | 3.04 | 0.0% | 74.3% | 1.7% | 0.403 | 0.00 |
| qwen3 | identity | 3.98 | 0.0% | 100.0% | 5.0% | 0.412 | 0.00 |
| qwen3 | phonetic | 3.85 | 0.0% | 100.0% | 3.9% | 0.412 | 0.00 |
| qwen3 | xlit | 0.65 | 0.0% | 100.0% | 0.1% | 0.194 | 0.00 |
| sarvam-1 | identity | 3.16 | 0.0% | 100.0% | 8.0% | 0.408 | 0.00 |
| sarvam-1 | phonetic | 3.12 | 0.0% | 100.0% | 5.7% | 0.404 | 0.00 |
| sarvam-1 | xlit | 3.07 | 0.0% | 100.0% | 4.3% | 0.466 | 0.00 |
| spearindic | identity | 5.68 | 0.0% | 100.0% | 4.4% | 0.373 | 0.00 |
| spearindic | phonetic | 4.79 | 0.0% | 100.0% | 3.1% | 0.390 | 0.00 |
| spearindic | xlit | 3.52 | 0.0% | 100.0% | 2.2% | 0.395 | 0.00 |
| tekken | identity | 3.98 | 0.0% | 100.0% | 5.8% | 0.417 | 0.00 |
| tekken | phonetic | 3.91 | 0.0% | 100.0% | 4.6% | 0.417 | 0.00 |
| tekken | xlit | 2.00 | 0.0% | 100.0% | 0.6% | 0.386 | 0.00 |

### Quality metrics, human romanized view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| deepseek-v3 | identity | 2.78 | 0.0% | 100.0% | 3.8% | 0.448 | 0.00 |
| deepseek-v3 | phonetic | 3.07 | 0.0% | 100.0% | 3.0% | 0.434 | 0.00 |
| deepseek-v3 | xlit | 1.52 | 0.0% | 100.0% | 0.2% | 0.363 | 0.00 |
| gpt-4 | identity | 2.70 | 0.0% | 100.0% | 4.6% | 0.442 | 0.00 |
| gpt-4 | phonetic | 2.98 | 0.0% | 100.0% | 3.7% | 0.427 | 0.00 |
| gpt-4 | xlit | 0.67 | 0.0% | 100.0% | 0.2% | 0.161 | 0.00 |
| gpt-4o | identity | 3.02 | 0.0% | 100.0% | 3.0% | 0.442 | 0.00 |
| gpt-4o | phonetic | 3.32 | 0.0% | 100.0% | 2.4% | 0.430 | 0.00 |
| gpt-4o | xlit | 2.73 | 0.0% | 100.0% | 0.7% | 0.430 | 0.00 |
| indicbert-v2 | identity | 3.54 | 0.0% | 16.8% | 3.1% | 0.387 | 0.00 |
| indicbert-v2 | phonetic | 3.62 | 0.0% | 16.8% | 2.2% | 0.380 | 0.00 |
| indicbert-v2 | xlit | 4.49 | 0.0% | 16.8% | 3.0% | 0.405 | 0.00 |
| muril | identity | 3.36 | 0.0% | 83.5% | 3.2% | 0.399 | 0.00 |
| muril | phonetic | 3.62 | 0.0% | 83.5% | 2.4% | 0.402 | 0.00 |
| muril | xlit | 4.01 | 0.0% | 83.5% | 3.1% | 0.420 | 0.00 |
| qwen3 | identity | 2.68 | 0.0% | 100.0% | 3.0% | 0.427 | 0.00 |
| qwen3 | phonetic | 2.96 | 0.0% | 100.0% | 2.4% | 0.413 | 0.00 |
| qwen3 | xlit | 0.79 | 0.0% | 100.0% | 0.1% | 0.202 | 0.00 |
| sarvam-1 | identity | 2.19 | 0.0% | 100.0% | 3.9% | 0.388 | 0.00 |
| sarvam-1 | phonetic | 2.40 | 0.0% | 100.0% | 3.0% | 0.381 | 0.00 |
| sarvam-1 | xlit | 3.56 | 0.0% | 100.0% | 6.1% | 0.476 | 0.00 |
| spearindic | identity | 3.41 | 0.0% | 100.0% | 3.0% | 0.410 | 0.00 |
| spearindic | phonetic | 3.60 | 0.0% | 100.0% | 2.2% | 0.413 | 0.00 |
| spearindic | xlit | 4.28 | 0.0% | 100.0% | 3.3% | 0.414 | 0.00 |
| tekken | identity | 2.76 | 0.0% | 100.0% | 3.8% | 0.442 | 0.00 |
| tekken | phonetic | 3.08 | 0.0% | 100.0% | 3.1% | 0.430 | 0.00 |
| tekken | xlit | 2.35 | 0.0% | 100.0% | 0.7% | 0.429 | 0.00 |

### Spelling robustness (real spelling variants, Dakshina lexicon)

| tokenizer | preprocessing | raw overlap | chance overlap | **corrected** | identical tokens | ms / 1k words |
|---|---|---:|---:|---:|---:|---:|
| gpt-4 | xlit | 0.866 | 0.275 | **0.815** | 44.4% | 4.3 |
| qwen3 | xlit | 0.860 | 0.267 | **0.810** | 44.4% | 28.6 |
| deepseek-v3 | xlit | 0.770 | 0.063 | **0.755** | 44.4% | 7.7 |
| tekken | xlit | 0.700 | 0.025 | **0.692** | 44.4% | 4.7 |
| gpt-4o | xlit | 0.688 | 0.022 | **0.681** | 44.4% | 2.7 |
| sarvam-1 | phonetic | 0.618 | 0.026 | **0.608** | 40.2% | 5.6 |
| sarvam-1 | xlit | 0.598 | 0.004 | **0.596** | 44.4% | 4.5 |
| muril | xlit | 0.581 | 0.004 | **0.579** | 44.4% | 5.7 |
| tekken | phonetic | 0.571 | 0.008 | **0.568** | 40.2% | 4.3 |
| qwen3 | phonetic | 0.571 | 0.010 | **0.567** | 40.2% | 6.2 |
| gpt-4 | phonetic | 0.571 | 0.010 | **0.567** | 40.2% | 3.4 |
| deepseek-v3 | phonetic | 0.568 | 0.008 | **0.565** | 40.2% | 6.5 |
| spearindic | xlit | 0.556 | 0.003 | **0.555** | 44.4% | 7.9 |
| gpt-4o | phonetic | 0.557 | 0.006 | **0.554** | 40.2% | 2.8 |
| indicbert-v2 | xlit | 0.547 | 0.002 | **0.546** | 44.4% | 4.1 |
| muril | phonetic | 0.526 | 0.004 | **0.524** | 40.2% | 6.4 |
| indicbert-v2 | phonetic | 0.526 | 0.006 | **0.523** | 40.2% | 4.4 |
| spearindic | phonetic | 0.525 | 0.005 | **0.523** | 40.2% | 15.6 |
| sarvam-1 | identity | 0.393 | 0.026 | **0.377** | 0.0% | 4.0 |
| tekken | identity | 0.306 | 0.009 | **0.300** | 0.0% | 3.2 |
| qwen3 | identity | 0.300 | 0.010 | **0.293** | 0.0% | 7.8 |
| gpt-4 | identity | 0.300 | 0.010 | **0.293** | 0.0% | 2.3 |
| deepseek-v3 | identity | 0.292 | 0.008 | **0.286** | 0.0% | 5.7 |
| gpt-4o | identity | 0.258 | 0.006 | **0.253** | 0.0% | 1.5 |
| spearindic | identity | 0.209 | 0.005 | **0.205** | 0.0% | 15.0 |
| muril | identity | 0.197 | 0.004 | **0.193** | 0.0% | 4.4 |
| indicbert-v2 | identity | 0.188 | 0.004 | **0.184** | 0.0% | 3.3 |

### Caveats

- **spearindic**: trained on IndicCMix: en/te/cm/tenglish views may be in its training data; trust only the human view
