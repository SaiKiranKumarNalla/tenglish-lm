# Tenglish tokenizer study: roadmap (revamp, 2026-11-30)

## Goal

**Research question:** romanized Telugu (Tenglish) has no standard spelling. *Where should spelling robustness come
from, and what does each option cost?*

| Route | Idea | Example |
|---|---|---|
| A. Transliterate back | convert Roman → Telugu script, then use a Telugu tokenizer | IndicXlit, Dakshina baselines |
| B. Normalise the Latin spelling | map variants to one key before tokenizing | phonetic key, phonokey (lossless) |
| C. Robust training | keep raw text, make the model/tokenizer tolerate variation | BPE-dropout, byte-level (ByT5-style) |
| D. Do nothing | large pretrained tokenizers as they are | o200k, Tekken, Llama, Gemma, Sarvam, MuRIL |

**Deliverable:** a reproducible benchmark + short report ("the Tenglish tax") that compares A–D on the same data with
the same metrics, and a small-model experiment showing whether better tokenizer scores mean a better model.

## What is built

| Piece | State | Where |
|---|---|---|
| Tokenizer interface, registry, preprocessors | ✅ solid | `tlm/tokenizers/` |
| Trainable schemes: BPE, Unigram, WordPiece, char, byte, akshara | ✅ | `trainable.py` |
| Pretrained: gpt2, qwen2.5, sarvam-1, muril, … | ✅ partial (no o200k, Tekken, Gemma, Llama yet) | `pretrained.py` |
| Metrics: fertility, chars/token, unk, round-trip, vocab use, Rényi, consistency | ✅ | `metrics.py` |
| Bench CLI + reports + plots, pytest suite, playground | ✅ | `bench/`, `tests/` |
| Phonetic key (lossy) | ✅ hand-written rules | `tlm/textnorm.py` |
| phonokey (lossless key + side channel) | ⚠️ prototype, built fast, local commit only | `phonokey.py`, `docs/PHONOKEY.md` |
| Data: Dakshina 300-sentence public set; movie corpus private (Colab) | ⚠️ small public eval | `tlm/tokenizers/data.py` |
| Tiny GPT / seq2seq training code from earlier stages | ✅ exists, not yet wired to tokenizer study | `tlm/tinygpt.py` |

## Known weaknesses (from the reading)

1. **Eval data is tiny** (205 train / 95 test sentences). Dakshina has a 25k-word lexicon (2.3 spellings/word)
   and 10k romanized sentences per language; we use a sliver.
2. **No transliteration baseline** (route A) — the obvious competitor is missing.
3. **No training-time robustness baseline** (route C: BPE-dropout, byte models).
4. **Missing frontier tokenizers** (o200k, Tekken, Llama 3, Gemma).
5. **No parity metric.** Petrov et al. 2023 measure premium vs English on parallel text (FLORES-200); we only report
   tokens/word.
6. **Cost in tokens, not bits.** Dakshina already uses bits-per-character / bits-per-native-character.
7. **phonokey's claims are untested inside a model.**

## Plan (milestones)

| # | Milestone | Output | Size |
|---|---|---|---|
| M1 | **Data:** load full Dakshina `te` (lexicon + 10k romanized sentences + native Wikipedia); proper train/dev/test | `data.py` mode `dakshina`; data card update | 1 session |
| M2 | **Baselines:** add o200k, cl100k, Tekken, Llama 3, Gemma; IndicXlit route (A); BPE-dropout + byte (C) | new registry entries | 1–2 sessions |
| M3 | **Metrics:** parity/premium on FLORES-200 (`eng_Latn` vs `tel_Telu` vs romanized); spelling consistency on the lexicon variants; bits-based cost | `metrics.py`, `bench` | 1 session |
| M4 | **Rebuild phonokey carefully:** spelling table from the Dakshina lexicon; side cost in bits; interleaved side pieces; ablations; review the code | `phonokey.py` v2 | 1–2 sessions |
| M5 | **Does it matter in a model?** train the same tiny GPT per tokenizer (A/B/C/D), compare BPNC and spelling-swap robustness | `bench/lm.py`, results | 2 sessions (Colab GPU) |
| M6 | **Write-up:** report + README + portfolio card; push | `docs/REPORT.md` | 1 session |

**Order:** M1 → M2 → M3 first (benchmark is credible before any new method), then M4, M5, M6.
Push to GitHub only after M3 (phonokey stays local until M4 review).

## Definition of done for each milestone
- tests pass (`pytest -q`), bench runs from one command, numbers reproduced twice
- one line logged in the Obsidian daily note: what changed + one number
