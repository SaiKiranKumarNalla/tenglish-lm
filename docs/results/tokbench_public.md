Mode: `public`. Data: {'source': 'docs/eval/normalization_dakshina300.jsonl', 'train_sentences': 205, 'test_sentences': 95, 'train_latin_lines': 2665}. Spelling probes: 552 words.

### Efficiency and robustness

Fertility = tokens per word (lower is better); consistency = token overlap between spellings of one word (higher is better); `-` = not applicable.

| tokenizer | preprocessing | vocab | Telugu | canonical | noisy | human | consistency |
|---|---|---:|---:|---:|---:|---:|---:|
| akshara | identity | 723 | 4.49 | - | - | - | - |
| byte | identity | 256 | 21.51 | 9.70 | 9.25 | 9.19 | 0.858 |
| byte | phonetic | 256 | - | 8.66 | 8.60 | 8.47 | 0.890 |
| char | identity | 100 | 7.90 | 9.67 | 9.22 | 9.19 | 0.857 |
| char | phonetic | 49 | - | 8.63 | 8.57 | 8.47 | 0.890 |
| hf_bpe-1000 | identity | 1,000 | 6.10 | 3.88 | 3.87 | 3.92 | 0.395 |
| hf_bpe-1000 | phonetic | 1,000 | - | 3.51 | 3.55 | 3.53 | 0.703 |
| hf_bpe-2000 | identity | 1,054 | 6.09 | 3.50 | 3.51 | 3.57 | 0.365 |
| hf_bpe-2000 | phonetic | 2,000 | - | 3.20 | 3.25 | 3.27 | 0.679 |
| hf_bpe-500 | identity | 500 | 6.37 | 4.66 | 4.60 | 4.65 | 0.469 |
| hf_bpe-500 | phonetic | 500 | - | 4.10 | 4.14 | 4.11 | 0.728 |
| spm_bpe-1000 | identity | 1,000 | 3.66 | 3.70 | 3.71 | 3.80 | 0.368 |
| spm_bpe-1000 | phonetic | 1,000 | - | 3.37 | 3.42 | 3.44 | 0.679 |
| spm_bpe-2000 | identity | 2,000 | 3.34 | 3.44 | 3.47 | 3.51 | 0.342 |
| spm_bpe-2000 | phonetic | 2,000 | - | 3.15 | 3.19 | 3.23 | 0.657 |
| spm_bpe-500 | identity | 500 | 4.15 | 4.16 | 4.15 | 4.18 | 0.417 |
| spm_bpe-500 | phonetic | 500 | - | 3.71 | 3.75 | 3.76 | 0.704 |
| spm_unigram-1000 | identity | 799 | 4.58 | 4.72 | 4.64 | 4.73 | 0.503 |
| spm_unigram-1000 | phonetic | 1,000 | - | 4.15 | 4.22 | 4.24 | 0.714 |
| spm_unigram-2000 | identity | 799 | 4.58 | 4.17 | 4.13 | 4.25 | 0.435 |
| spm_unigram-2000 | phonetic | 2,000 | - | 3.28 | 3.29 | 3.36 | 0.654 |
| spm_unigram-500 | identity | 500 | 4.91 | 5.12 | 5.05 | 5.09 | 0.548 |
| spm_unigram-500 | phonetic | 500 | - | 4.78 | 4.85 | 4.82 | 0.756 |
| wordpiece-1000 | identity | 1,000 | 3.58 | 3.64 | 3.69 | 3.71 | 0.396 |
| wordpiece-1000 | phonetic | 1,000 | - | 3.36 | 3.41 | 3.39 | 0.685 |
| wordpiece-2000 | identity | 2,000 | 3.27 | 3.39 | 3.41 | 3.43 | 0.355 |
| wordpiece-2000 | phonetic | 2,000 | - | 3.07 | 3.10 | 3.13 | 0.670 |
| wordpiece-500 | identity | 500 | 4.20 | 4.16 | 4.16 | 4.16 | 0.449 |
| wordpiece-500 | phonetic | 500 | - | 3.73 | 3.75 | 3.74 | 0.717 |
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

### Quality metrics, noisy romanized view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) |
|---|---|---:|---:|---:|---:|---:|
| byte | identity | 1.00 | 0.0% | 100.0% | 18.4% | 0.425 |
| byte | phonetic | 1.07 | 0.0% | 100.0% | 17.2% | 0.431 |
| char | identity | 1.00 | 0.0% | 98.9% | 81.8% | 0.587 |
| char | phonetic | 1.08 | 0.0% | 100.0% | 85.7% | 0.613 |
| hf_bpe-1000 | identity | 2.39 | 0.0% | 100.0% | 53.2% | 0.726 |
| hf_bpe-1000 | phonetic | 2.60 | 0.0% | 100.0% | 47.3% | 0.702 |
| hf_bpe-2000 | identity | 2.63 | 0.0% | 100.0% | 34.1% | 0.676 |
| hf_bpe-2000 | phonetic | 2.84 | 0.0% | 100.0% | 30.3% | 0.654 |
| hf_bpe-500 | identity | 2.00 | 0.0% | 100.0% | 55.6% | 0.751 |
| hf_bpe-500 | phonetic | 2.23 | 0.0% | 100.0% | 54.0% | 0.741 |
| spm_bpe-1000 | identity | 2.49 | 0.0% | 94.7% | 59.0% | 0.739 |
| spm_bpe-1000 | phonetic | 2.70 | 0.0% | 94.7% | 52.0% | 0.713 |
| spm_bpe-2000 | identity | 2.66 | 0.0% | 94.7% | 34.6% | 0.679 |
| spm_bpe-2000 | phonetic | 2.89 | 0.0% | 94.7% | 30.4% | 0.655 |
| spm_bpe-500 | identity | 2.22 | 0.0% | 94.7% | 83.6% | 0.792 |
| spm_bpe-500 | phonetic | 2.46 | 0.0% | 94.7% | 77.6% | 0.770 |
| spm_unigram-1000 | identity | 1.99 | 0.0% | 94.7% | 33.1% | 0.577 |
| spm_unigram-1000 | phonetic | 2.18 | 0.0% | 94.7% | 34.8% | 0.557 |
| spm_unigram-2000 | identity | 2.23 | 0.0% | 94.7% | 23.8% | 0.557 |
| spm_unigram-2000 | phonetic | 2.81 | 0.0% | 94.7% | 30.6% | 0.597 |
| spm_unigram-500 | identity | 1.83 | 0.0% | 94.7% | 46.4% | 0.617 |
| spm_unigram-500 | phonetic | 1.90 | 0.0% | 94.7% | 41.6% | 0.579 |
| wordpiece-1000 | identity | 2.50 | 0.1% | 97.9% | 60.2% | 0.741 |
| wordpiece-1000 | phonetic | 2.71 | 0.0% | 98.9% | 55.5% | 0.715 |
| wordpiece-2000 | identity | 2.71 | 0.1% | 97.9% | 37.0% | 0.682 |
| wordpiece-2000 | phonetic | 2.97 | 0.0% | 98.9% | 34.4% | 0.676 |
| wordpiece-500 | identity | 2.22 | 0.1% | 97.9% | 81.6% | 0.789 |
| wordpiece-500 | phonetic | 2.46 | 0.0% | 98.9% | 78.6% | 0.771 |
| bloom | identity | 2.83 | 0.0% | 100.0% | 0.4% | 0.425 |
| bloom | phonetic | 3.15 | 0.0% | 100.0% | 0.3% | 0.409 |
| gpt2 | identity | 2.45 | 0.0% | 100.0% | 1.5% | 0.441 |
| gpt2 | phonetic | 2.66 | 0.0% | 100.0% | 1.3% | 0.429 |
| indicbert-v2 | identity | 3.28 | 0.0% | 23.2% | 0.4% | 0.384 |
| indicbert-v2 | phonetic | 3.46 | 0.0% | 23.2% | 0.4% | 0.376 |
| mistral-7b | identity | 2.42 | 0.0% | 100.0% | 2.2% | 0.466 |
| mistral-7b | phonetic | 2.64 | 0.0% | 100.0% | 2.0% | 0.455 |
| mt5 | identity | 3.02 | 0.0% | 94.7% | 0.4% | 0.340 |
| mt5 | phonetic | 3.35 | 0.0% | 94.7% | 0.4% | 0.347 |
| muril | identity | 3.24 | 0.0% | 76.8% | 0.5% | 0.405 |
| muril | phonetic | 3.50 | 0.0% | 76.8% | 0.5% | 0.394 |
| qwen2.5 | identity | 2.62 | 0.0% | 100.0% | 0.6% | 0.423 |
| qwen2.5 | phonetic | 2.88 | 0.0% | 100.0% | 0.5% | 0.415 |
| sarvam-1 | identity | 2.12 | 0.0% | 100.0% | 0.8% | 0.384 |
| sarvam-1 | phonetic | 2.31 | 0.0% | 100.0% | 0.7% | 0.384 |
| sarvam-2b | identity | 2.12 | 0.0% | 100.0% | 0.9% | 0.386 |
| sarvam-2b | phonetic | 2.31 | 0.0% | 100.0% | 0.8% | 0.386 |
| xlm-r | identity | 3.04 | 0.0% | 94.7% | 0.4% | 0.416 |
| xlm-r | phonetic | 3.34 | 0.0% | 94.7% | 0.4% | 0.404 |

### Quality metrics, human romanized view

| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) |
|---|---|---:|---:|---:|---:|---:|
| byte | identity | 1.00 | 0.0% | 100.0% | 16.0% | 0.423 |
| byte | phonetic | 1.09 | 0.0% | 100.0% | 15.6% | 0.435 |
| char | identity | 1.00 | 0.0% | 100.0% | 74.5% | 0.585 |
| char | phonetic | 1.09 | 0.0% | 100.0% | 81.6% | 0.619 |
| hf_bpe-1000 | identity | 2.35 | 0.0% | 100.0% | 49.8% | 0.711 |
| hf_bpe-1000 | phonetic | 2.60 | 0.0% | 100.0% | 46.6% | 0.700 |
| hf_bpe-2000 | identity | 2.58 | 0.0% | 100.0% | 31.5% | 0.668 |
| hf_bpe-2000 | phonetic | 2.81 | 0.0% | 100.0% | 28.9% | 0.650 |
| hf_bpe-500 | identity | 1.98 | 0.0% | 100.0% | 53.0% | 0.736 |
| hf_bpe-500 | phonetic | 2.24 | 0.0% | 100.0% | 52.4% | 0.738 |
| spm_bpe-1000 | identity | 2.42 | 0.0% | 100.0% | 54.4% | 0.720 |
| spm_bpe-1000 | phonetic | 2.67 | 0.0% | 100.0% | 50.5% | 0.708 |
| spm_bpe-2000 | identity | 2.62 | 0.0% | 100.0% | 32.3% | 0.674 |
| spm_bpe-2000 | phonetic | 2.85 | 0.0% | 100.0% | 29.2% | 0.651 |
| spm_bpe-500 | identity | 2.20 | 0.0% | 100.0% | 80.4% | 0.777 |
| spm_bpe-500 | phonetic | 2.45 | 0.0% | 100.0% | 74.8% | 0.768 |
| spm_unigram-1000 | identity | 1.95 | 0.0% | 100.0% | 31.5% | 0.559 |
| spm_unigram-1000 | phonetic | 2.17 | 0.0% | 100.0% | 34.2% | 0.555 |
| spm_unigram-2000 | identity | 2.16 | 0.0% | 100.0% | 22.7% | 0.540 |
| spm_unigram-2000 | phonetic | 2.73 | 0.0% | 100.0% | 28.9% | 0.589 |
| spm_unigram-500 | identity | 1.81 | 0.0% | 100.0% | 45.2% | 0.603 |
| spm_unigram-500 | phonetic | 1.91 | 0.0% | 100.0% | 41.4% | 0.580 |
| wordpiece-1000 | identity | 2.48 | 0.0% | 98.9% | 57.9% | 0.720 |
| wordpiece-1000 | phonetic | 2.71 | 0.0% | 98.9% | 55.1% | 0.715 |
| wordpiece-2000 | identity | 2.68 | 0.0% | 98.9% | 35.5% | 0.668 |
| wordpiece-2000 | phonetic | 2.94 | 0.0% | 98.9% | 32.8% | 0.670 |
| wordpiece-500 | identity | 2.21 | 0.0% | 98.9% | 80.8% | 0.780 |
| wordpiece-500 | phonetic | 2.46 | 0.0% | 98.9% | 78.0% | 0.768 |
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

### Skipped tokenizers

| tokenizer | reason |
|---|---|
| llama-3.2 | meta-llama/Llama-3.2-1B: gated repo (needs access / login on Hugging Face) |
| gemma-2 | google/gemma-2-2b: gated repo (needs access / login on Hugging Face) |
