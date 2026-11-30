Mode: `public`. Data: {'source': 'docs/eval/normalization_dakshina300.jsonl', 'train_sentences': 205, 'test_sentences': 95, 'train_latin_lines': 2665}. Spelling probes: 552 words.

### Efficiency and robustness

Fertility = tokens per word (lower is better); consistency = token overlap between spellings of one word (higher is better); `-` = not applicable.

| tokenizer | preprocessing | vocab | Telugu | canonical | noisy | human | consistency |
|---|---|---:|---:|---:|---:|---:|---:|
| phonokey-1000 | identity | 1,016 | - | 4.22 | 4.03 | 4.12 | 0.679 |
| phonokey-2000 | identity | 2,016 | - | 4.00 | 3.79 | 3.91 | 0.657 |
| phonokey_wp-1000 | identity | 1,016 | - | 4.20 | 4.01 | 4.06 | 0.685 |
| phonokey_wp-2000 | identity | 2,016 | - | 3.93 | 3.72 | 3.81 | 0.669 |
| spm_bpe-1000 | identity | 1,000 | 3.66 | 3.70 | 3.71 | 3.80 | 0.368 |
| spm_bpe-1000 | phonetic | 1,000 | - | 3.37 | 3.42 | 3.44 | 0.679 |
| spm_bpe-2000 | identity | 2,000 | 3.34 | 3.44 | 3.47 | 3.51 | 0.342 |
| spm_bpe-2000 | phonetic | 2,000 | - | 3.15 | 3.19 | 3.23 | 0.657 |
| wordpiece-1000 | identity | 1,000 | 3.58 | 3.64 | 3.69 | 3.71 | 0.396 |
| wordpiece-1000 | phonetic | 1,000 | - | 3.36 | 3.40 | 3.39 | 0.684 |
| wordpiece-2000 | identity | 2,000 | 3.27 | 3.39 | 3.41 | 3.43 | 0.355 |
| wordpiece-2000 | phonetic | 2,000 | - | 3.07 | 3.11 | 3.12 | 0.670 |
| gpt2 | identity | 50,257 | 21.44 | 3.93 | 3.77 | 3.71 | 0.391 |
| gpt2 | phonetic | 50,257 | - | 3.48 | 3.47 | 3.37 | 0.684 |
| muril | identity | 197,258 | 2.23 | 2.95 | 2.85 | 2.72 | 0.242 |
| muril | phonetic | 197,258 | - | 2.58 | 2.63 | 2.53 | 0.614 |
| sarvam-1 | identity | 68,096 | 2.62 | 4.52 | 4.35 | 4.21 | 0.464 |
| sarvam-1 | phonetic | 68,096 | - | 3.99 | 3.99 | 3.85 | 0.716 |

### Quality metrics, noisy romanized view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| phonokey-1000 | identity | 2.29 | 0.0% | 94.7% | 79.2% | 0.750 | 0.61 |
| phonokey-2000 | identity | 2.43 | 0.0% | 94.7% | 44.3% | 0.692 | 0.61 |
| phonokey_wp-1000 | identity | 2.30 | 0.0% | 98.9% | 82.7% | 0.750 | 0.61 |
| phonokey_wp-2000 | identity | 2.48 | 0.0% | 98.9% | 48.2% | 0.710 | 0.61 |
| spm_bpe-1000 | identity | 2.49 | 0.0% | 94.7% | 59.0% | 0.739 | 0.00 |
| spm_bpe-1000 | phonetic | 2.70 | 0.0% | 94.7% | 52.0% | 0.713 | 0.00 |
| spm_bpe-2000 | identity | 2.66 | 0.0% | 94.7% | 34.6% | 0.679 | 0.00 |
| spm_bpe-2000 | phonetic | 2.89 | 0.0% | 94.7% | 30.4% | 0.655 | 0.00 |
| wordpiece-1000 | identity | 2.50 | 0.1% | 97.9% | 60.2% | 0.741 | 0.00 |
| wordpiece-1000 | phonetic | 2.71 | 0.0% | 98.9% | 55.4% | 0.715 | 0.00 |
| wordpiece-2000 | identity | 2.71 | 0.1% | 97.9% | 37.0% | 0.682 | 0.00 |
| wordpiece-2000 | phonetic | 2.97 | 0.0% | 98.9% | 34.4% | 0.674 | 0.00 |
| gpt2 | identity | 2.45 | 0.0% | 100.0% | 1.5% | 0.441 | 0.00 |
| gpt2 | phonetic | 2.66 | 0.0% | 100.0% | 1.3% | 0.429 | 0.00 |
| muril | identity | 3.24 | 0.0% | 76.8% | 0.5% | 0.405 | 0.00 |
| muril | phonetic | 3.50 | 0.0% | 76.8% | 0.5% | 0.394 | 0.00 |
| sarvam-1 | identity | 2.12 | 0.0% | 100.0% | 0.8% | 0.384 | 0.00 |
| sarvam-1 | phonetic | 2.31 | 0.0% | 100.0% | 0.7% | 0.384 | 0.00 |

### Quality metrics, human romanized view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |
|---|---|---:|---:|---:|---:|---:|---:|
| phonokey-1000 | identity | 2.23 | 0.0% | 100.0% | 79.9% | 0.749 | 0.68 |
| phonokey-2000 | identity | 2.35 | 0.0% | 100.0% | 44.2% | 0.691 | 0.68 |
| phonokey_wp-1000 | identity | 2.26 | 0.0% | 98.9% | 84.4% | 0.756 | 0.68 |
| phonokey_wp-2000 | identity | 2.41 | 0.0% | 98.9% | 47.7% | 0.708 | 0.68 |
| spm_bpe-1000 | identity | 2.42 | 0.0% | 100.0% | 54.4% | 0.720 | 0.00 |
| spm_bpe-1000 | phonetic | 2.67 | 0.0% | 100.0% | 50.5% | 0.708 | 0.00 |
| spm_bpe-2000 | identity | 2.62 | 0.0% | 100.0% | 32.3% | 0.674 | 0.00 |
| spm_bpe-2000 | phonetic | 2.85 | 0.0% | 100.0% | 29.2% | 0.651 | 0.00 |
| wordpiece-1000 | identity | 2.48 | 0.0% | 98.9% | 57.9% | 0.720 | 0.00 |
| wordpiece-1000 | phonetic | 2.71 | 0.0% | 98.9% | 55.1% | 0.714 | 0.00 |
| wordpiece-2000 | identity | 2.68 | 0.0% | 98.9% | 35.6% | 0.668 | 0.00 |
| wordpiece-2000 | phonetic | 2.94 | 0.0% | 98.9% | 32.8% | 0.670 | 0.00 |
| gpt2 | identity | 2.48 | 0.0% | 100.0% | 1.5% | 0.437 | 0.00 |
| gpt2 | phonetic | 2.73 | 0.0% | 100.0% | 1.3% | 0.423 | 0.00 |
| muril | identity | 3.38 | 0.0% | 81.1% | 0.5% | 0.393 | 0.00 |
| muril | phonetic | 3.63 | 0.0% | 81.1% | 0.4% | 0.392 | 0.00 |
| sarvam-1 | identity | 2.18 | 0.0% | 100.0% | 0.8% | 0.389 | 0.00 |
| sarvam-1 | phonetic | 2.39 | 0.0% | 100.0% | 0.8% | 0.381 | 0.00 |
