Mode: `open`. Data: {'source': 'IndicCMix te (MIT) + Dakshina te (CC BY-SA)', 'train_sentences': 94453, 'test_sentences': 2000, 'human_sentences': 2000, 'variant_words': 1500}. Spelling probes: 1500 words.

### Efficiency and robustness

Fertility = tokens per word (lower is better); consistency = chance-corrected token overlap between real spellings of one word (0 = no better than unrelated words, 1 = identical tokens); `-` = not applicable.

| tokenizer | preprocessing | vocab | Tenglish | human romanized | consistency |
|---|---|---:|---:|---:|---:|
| ext_tekken-16000 | identity | 147,072 | 1.29 | 2.51 | 0.250 |
| ext_tekken-16000 | phonetic | 147,072 | 1.26 | 2.18 | 0.530 |
| pk_tekken-16000 | identity | 147,088 | 1.50 | 2.90 | 0.530 |
| pk_tekken-8000 | identity | 139,088 | 1.53 | 3.03 | 0.541 |
| pk_tekken_lex-16000 | identity | 147,088 | 1.50 | 2.82 | 0.530 |
| pk_tekken_lex-8000 | identity | 139,088 | 1.53 | 2.95 | 0.541 |
| sarvam-1 | identity | 68,096 | 2.42 | 4.21 | 0.377 |
| sarvam-1 | phonetic | 68,096 | 2.45 | 3.85 | 0.608 |
| tekken | identity | 131,072 | 1.92 | 3.35 | 0.300 |
| tekken | phonetic | 131,072 | 1.96 | 3.00 | 0.568 |

### Quality metrics, Tenglish (romanized code-mixed) view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| ext_tekken-16000 | identity | 5.94 | 0.0% | 100.0% | 6.9% | 0.375 | 0.00 |
| ext_tekken-16000 | phonetic | 6.07 | 0.0% | 0.0% | 6.0% | 0.372 | 0.00 |
| pk_tekken-16000 | identity | 5.11 | 0.0% | 100.0% | 6.9% | 0.380 | 0.24 |
| pk_tekken-8000 | identity | 5.00 | 0.0% | 100.0% | 7.1% | 0.385 | 0.24 |
| pk_tekken_lex-16000 | identity | 5.11 | 0.0% | 100.0% | 6.9% | 0.380 | 0.24 |
| pk_tekken_lex-8000 | identity | 4.99 | 0.0% | 100.0% | 7.1% | 0.385 | 0.24 |
| sarvam-1 | identity | 3.16 | 0.0% | 100.0% | 8.0% | 0.408 | 0.00 |
| sarvam-1 | phonetic | 3.12 | 0.0% | 0.0% | 5.7% | 0.404 | 0.00 |
| tekken | identity | 3.98 | 0.0% | 100.0% | 5.8% | 0.417 | 0.00 |
| tekken | phonetic | 3.91 | 0.0% | 0.0% | 4.6% | 0.417 | 0.00 |

### Quality metrics, human romanized view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| ext_tekken-16000 | identity | 3.68 | 0.0% | 100.0% | 5.5% | 0.451 | 0.00 |
| ext_tekken-16000 | phonetic | 4.24 | 0.0% | 2.6% | 4.9% | 0.435 | 0.00 |
| pk_tekken-16000 | identity | 3.19 | 0.0% | 100.0% | 6.9% | 0.463 | 0.72 |
| pk_tekken-8000 | identity | 3.05 | 0.0% | 100.0% | 6.6% | 0.469 | 0.72 |
| pk_tekken_lex-16000 | identity | 3.27 | 0.0% | 100.0% | 6.7% | 0.459 | 0.64 |
| pk_tekken_lex-8000 | identity | 3.13 | 0.0% | 100.0% | 6.3% | 0.465 | 0.64 |
| sarvam-1 | identity | 2.19 | 0.0% | 100.0% | 3.9% | 0.388 | 0.00 |
| sarvam-1 | phonetic | 2.40 | 0.0% | 2.6% | 3.0% | 0.381 | 0.00 |
| tekken | identity | 2.76 | 0.0% | 100.0% | 3.8% | 0.442 | 0.00 |
| tekken | phonetic | 3.08 | 0.0% | 2.6% | 3.1% | 0.430 | 0.00 |

### Spelling robustness (real spelling variants, Dakshina lexicon)

| tokenizer | preprocessing | raw overlap | chance overlap | **corrected** | identical tokens | ms / 1k words |
|---|---|---:|---:|---:|---:|---:|
| sarvam-1 | phonetic | 0.618 | 0.026 | **0.608** | 40.2% | 12.3 |
| tekken | phonetic | 0.571 | 0.008 | **0.568** | 40.2% | 4.7 |
| pk_tekken-8000 | identity | 0.543 | 0.004 | **0.541** | 40.2% | 8.0 |
| pk_tekken_lex-8000 | identity | 0.543 | 0.004 | **0.541** | 40.2% | 7.0 |
| ext_tekken-16000 | phonetic | 0.532 | 0.004 | **0.530** | 40.2% | 2.4 |
| pk_tekken-16000 | identity | 0.532 | 0.004 | **0.530** | 40.2% | 8.0 |
| pk_tekken_lex-16000 | identity | 0.532 | 0.004 | **0.530** | 40.2% | 7.7 |
| sarvam-1 | identity | 0.393 | 0.026 | **0.377** | 0.0% | 9.6 |
| tekken | identity | 0.306 | 0.009 | **0.300** | 0.0% | 3.3 |
| ext_tekken-16000 | identity | 0.254 | 0.005 | **0.250** | 0.0% | 1.2 |
