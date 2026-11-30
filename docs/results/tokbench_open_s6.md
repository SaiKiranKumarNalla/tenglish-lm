Mode: `open`. Data: {'source': 'IndicCMix te (MIT) + Dakshina te (CC BY-SA)', 'train_sentences': 94453, 'test_sentences': 2000, 'human_sentences': 2000, 'variant_words': 1500}. Spelling probes: 1500 words.

### Efficiency and robustness

Fertility = tokens per word (lower is better); consistency = chance-corrected token overlap between real spellings of one word (0 = no better than unrelated words, 1 = identical tokens); `-` = not applicable.

| tokenizer | preprocessing | vocab | Tenglish | human romanized | consistency |
|---|---|---:|---:|---:|---:|
| ext_o200k-16000 | identity | 215,998 | 1.25 | 2.41 | 0.219 |
| ext_o200k-16000 | phonetic | 215,998 | 1.23 | 2.11 | 0.524 |
| ext_o200k-2000 | identity | 201,998 | 1.35 | 2.73 | 0.236 |
| ext_o200k-2000 | phonetic | 201,998 | 1.34 | 2.42 | 0.543 |
| ext_o200k-8000 | identity | 207,998 | 1.28 | 2.53 | 0.224 |
| ext_o200k-8000 | phonetic | 207,998 | 1.26 | 2.22 | 0.530 |
| ext_tekken-16000 | identity | 147,072 | 1.29 | 2.51 | 0.250 |
| ext_tekken-16000 | phonetic | 147,072 | 1.26 | 2.18 | 0.530 |
| ext_tekken-2000 | identity | 133,072 | 1.42 | 2.90 | 0.278 |
| ext_tekken-2000 | phonetic | 133,072 | 1.40 | 2.56 | 0.555 |
| ext_tekken-8000 | identity | 139,072 | 1.32 | 2.66 | 0.260 |
| ext_tekken-8000 | phonetic | 139,072 | 1.30 | 2.31 | 0.541 |
| gpt-4o | identity | 200,019 | 1.77 | 3.05 | 0.253 |
| gpt-4o | phonetic | 200,019 | 1.81 | 2.78 | 0.554 |
| sarvam-1 | identity | 68,096 | 2.42 | 4.21 | 0.377 |
| sarvam-1 | phonetic | 68,096 | 2.45 | 3.85 | 0.608 |
| tekken | identity | 131,072 | 1.92 | 3.35 | 0.300 |
| tekken | phonetic | 131,072 | 1.96 | 3.00 | 0.568 |

### Quality metrics, Tenglish (romanized code-mixed) view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| ext_o200k-16000 | identity | 6.13 | 0.0% | 100.0% | 4.8% | 0.361 | 0.00 |
| ext_o200k-16000 | phonetic | 6.24 | 0.0% | 100.0% | 4.2% | 0.358 | 0.00 |
| ext_o200k-2000 | identity | 5.66 | 0.0% | 100.0% | 4.7% | 0.373 | 0.00 |
| ext_o200k-2000 | phonetic | 5.71 | 0.0% | 100.0% | 3.9% | 0.372 | 0.00 |
| ext_o200k-8000 | identity | 6.00 | 0.0% | 100.0% | 4.9% | 0.365 | 0.00 |
| ext_o200k-8000 | phonetic | 6.10 | 0.0% | 100.0% | 4.3% | 0.362 | 0.00 |
| ext_tekken-16000 | identity | 5.94 | 0.0% | 100.0% | 6.9% | 0.375 | 0.00 |
| ext_tekken-16000 | phonetic | 6.07 | 0.0% | 100.0% | 6.0% | 0.372 | 0.00 |
| ext_tekken-2000 | identity | 5.39 | 0.0% | 100.0% | 6.7% | 0.392 | 0.00 |
| ext_tekken-2000 | phonetic | 5.46 | 0.0% | 100.0% | 5.5% | 0.390 | 0.00 |
| ext_tekken-8000 | identity | 5.78 | 0.0% | 100.0% | 7.1% | 0.381 | 0.00 |
| ext_tekken-8000 | phonetic | 5.91 | 0.0% | 100.0% | 6.1% | 0.378 | 0.00 |
| gpt-4o | identity | 4.33 | 0.0% | 100.0% | 4.1% | 0.398 | 0.00 |
| gpt-4o | phonetic | 4.23 | 0.0% | 100.0% | 3.4% | 0.398 | 0.00 |
| sarvam-1 | identity | 3.16 | 0.0% | 100.0% | 8.0% | 0.408 | 0.00 |
| sarvam-1 | phonetic | 3.12 | 0.0% | 100.0% | 5.7% | 0.404 | 0.00 |
| tekken | identity | 3.98 | 0.0% | 100.0% | 5.8% | 0.417 | 0.00 |
| tekken | phonetic | 3.91 | 0.0% | 100.0% | 4.6% | 0.417 | 0.00 |

### Quality metrics, human romanized view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| ext_o200k-16000 | identity | 3.83 | 0.0% | 100.0% | 4.1% | 0.436 | 0.00 |
| ext_o200k-16000 | phonetic | 4.38 | 0.0% | 100.0% | 3.6% | 0.419 | 0.00 |
| ext_o200k-2000 | identity | 3.37 | 0.0% | 100.0% | 3.4% | 0.445 | 0.00 |
| ext_o200k-2000 | phonetic | 3.81 | 0.0% | 100.0% | 2.8% | 0.432 | 0.00 |
| ext_o200k-8000 | identity | 3.65 | 0.0% | 100.0% | 3.8% | 0.441 | 0.00 |
| ext_o200k-8000 | phonetic | 4.16 | 0.0% | 100.0% | 3.3% | 0.425 | 0.00 |
| ext_tekken-16000 | identity | 3.68 | 0.0% | 100.0% | 5.5% | 0.451 | 0.00 |
| ext_tekken-16000 | phonetic | 4.24 | 0.0% | 100.0% | 4.9% | 0.435 | 0.00 |
| ext_tekken-2000 | identity | 3.18 | 0.0% | 100.0% | 4.4% | 0.458 | 0.00 |
| ext_tekken-2000 | phonetic | 3.61 | 0.0% | 100.0% | 3.7% | 0.447 | 0.00 |
| ext_tekken-8000 | identity | 3.47 | 0.0% | 100.0% | 5.1% | 0.456 | 0.00 |
| ext_tekken-8000 | phonetic | 4.00 | 0.0% | 100.0% | 4.5% | 0.442 | 0.00 |
| gpt-4o | identity | 3.02 | 0.0% | 100.0% | 3.0% | 0.442 | 0.00 |
| gpt-4o | phonetic | 3.32 | 0.0% | 100.0% | 2.4% | 0.430 | 0.00 |
| sarvam-1 | identity | 2.19 | 0.0% | 100.0% | 3.9% | 0.388 | 0.00 |
| sarvam-1 | phonetic | 2.40 | 0.0% | 100.0% | 3.0% | 0.381 | 0.00 |
| tekken | identity | 2.76 | 0.0% | 100.0% | 3.8% | 0.442 | 0.00 |
| tekken | phonetic | 3.08 | 0.0% | 100.0% | 3.1% | 0.430 | 0.00 |

### Spelling robustness (real spelling variants, Dakshina lexicon)

| tokenizer | preprocessing | raw overlap | chance overlap | **corrected** | identical tokens | ms / 1k words |
|---|---|---:|---:|---:|---:|---:|
| sarvam-1 | phonetic | 0.618 | 0.026 | **0.608** | 40.2% | 5.7 |
| tekken | phonetic | 0.571 | 0.008 | **0.568** | 40.2% | 4.2 |
| ext_tekken-2000 | phonetic | 0.557 | 0.005 | **0.555** | 40.2% | 2.4 |
| gpt-4o | phonetic | 0.557 | 0.006 | **0.554** | 40.2% | 3.1 |
| ext_o200k-2000 | phonetic | 0.545 | 0.004 | **0.543** | 40.2% | 3.5 |
| ext_tekken-8000 | phonetic | 0.543 | 0.004 | **0.541** | 40.2% | 2.5 |
| ext_tekken-16000 | phonetic | 0.532 | 0.004 | **0.530** | 40.2% | 2.5 |
| ext_o200k-8000 | phonetic | 0.532 | 0.003 | **0.530** | 40.2% | 2.6 |
| ext_o200k-16000 | phonetic | 0.525 | 0.002 | **0.524** | 40.2% | 2.5 |
| sarvam-1 | identity | 0.393 | 0.026 | **0.377** | 0.0% | 5.5 |
| tekken | identity | 0.306 | 0.009 | **0.300** | 0.0% | 3.4 |
| ext_tekken-2000 | identity | 0.283 | 0.006 | **0.278** | 0.0% | 1.2 |
| ext_tekken-8000 | identity | 0.264 | 0.005 | **0.260** | 0.0% | 1.1 |
| gpt-4o | identity | 0.258 | 0.006 | **0.253** | 0.0% | 1.5 |
| ext_tekken-16000 | identity | 0.254 | 0.005 | **0.250** | 0.0% | 1.1 |
| ext_o200k-2000 | identity | 0.240 | 0.004 | **0.236** | 0.0% | 1.4 |
| ext_o200k-8000 | identity | 0.227 | 0.004 | **0.224** | 0.0% | 1.7 |
| ext_o200k-16000 | identity | 0.222 | 0.004 | **0.219** | 0.0% | 1.4 |
