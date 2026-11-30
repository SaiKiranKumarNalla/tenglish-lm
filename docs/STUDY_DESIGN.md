# Tenglish tokenization: study design and decision log

Status: draft for discussion (2026-11-30). Every decision has the same structure:
**Decision · Options · Prior work · What prior work misses · Why we choose this · How we test it.**
Citations marked (verify) are from memory and must be checked before the write-up.

**Deliverable (decided):** a tokenizer *extension* for an existing open LLM, so current models handle Tenglish
better, released on Hugging Face with a model card and the benchmark that justifies it.
**Main comparison (decided):** Sarvam's tokenizer and methods are the reference point at every phase.
**Compute:** Colab Pro (GPU runs) + Mistral Vibe CLI / Claude Code locally.
**Data policy (decided):** the movie corpus (YouTube subtitles, Drive `Tenglish_LM`) is private research data, used
only inside Colab via Drive mount and never committed or uploaded. Released: numbers, plots, the tokenizer, a data card
(source, size, cleaning; no text) and extraction scripts. Public, reproducible evaluation uses Dakshina + FLORES-200.

---

## 0. Problem decomposition

| Sub-problem | Example | Who addressed it | What they miss for Tenglish |
|---|---|---|---|
| Script | `ఇంట్లో` vs `intlo` | Sarvam / OpenHathi train on native + romanized Hindi (verify); RomanSetu (Husain 2024) | Treat romanization as deterministic; same word in two scripts still gets unrelated tokens |
| Spelling | `enti` / `yenti` / `entii` | Dakshina (Roark 2020) documents it; IME auto-correct (Wolf-Sonkin 2019) | No tokenizer is designed around it; LMs see variants as different words |
| Code-mixing | `nenu office ki late ayya` | LinCE/GLUECoS benchmarks (verify); Dravidian-CodeMix shared tasks | Benchmarks test tasks, not tokenization; English words share vocab budget with Telugu |
| Morphology | `intlo` = `illu` + `lo` | Morfessor; Indic tokenizers trained on native script | Romanized agglutination never studied for tokenization |
| Cost | tokens → $, latency, context | Petrov 2023, Ahia 2023 (parity / price) | Measured on standard-script text only, never on romanized varieties |

---

## D1. What counts as a good tokenizer? (metrics)

- **Options:** fertility only (common practice) · compression + parity · intrinsic + downstream.
- **Prior work:** fertility & continued words (Rust 2021); Rényi efficiency (Zouhar 2023); parity / premium (Petrov 2023);
  price per language (Ahia 2023); morphological alignment (e.g. MorphScore, verify); bits per character (Dakshina used
  BPC/BPNC to compare scripts).
- **What it misses:** Schmidt 2024 ("Tokenization is more than compression") shows fewer tokens ≠ better model.
  None of the metrics cover *spelling* or *script* consistency.
- **Choice:** a metric panel in 5 families (efficiency, fairness/$, robustness, linguistic fit, health) plus one
  downstream check. Each metric must answer a sub-problem above; no metric without a reason.
- **Test:** report all of them for every tokenizer; check which intrinsic metrics predict the downstream one
  (rank correlation). That is itself a finding.

## D2. Subword at all, or bytes/characters?

- **Options:** word-level · subword · character · byte · byte-patch (BLT).
- **Prior work:** subword (Sennrich 2016) is the industry default; ByT5 (Xue 2022), CANINE (Clark 2022) are
  robust to misspellings; BLT (Pagnoni 2024) dynamic patches.
- **What it misses:** byte/char models are robust but sequences are 3–5× longer, and Telugu UTF-8 is 3 bytes per
  character, so the cost hits Telugu hardest (Petrov: byte premium > 4× for some languages). Not compatible with
  extending an existing LLM (our deliverable).
- **Choice:** subword, because the deliverable extends an existing subword LLM. Byte/char stay in the benchmark as the
  robustness ceiling.

## D3. BPE vs Unigram (both are subword algorithms)

- **Clarification:** "subword" is the family; BPE, Unigram LM and WordPiece are *algorithms* for learning a subword
  vocabulary. The question is which algorithm.
- **Prior work:** BPE (Sennrich 2016): greedy merges, deterministic. Unigram LM (Kudo 2018): probabilistic, keeps
  several segmentations, supports subword regularisation. Bostrom & Durrett 2020 (verify) found Unigram aligns better
  with morphology. Most frontier tokenizers (Tekken, o200k, Llama 3) are byte-level BPE.
- **What it misses:** comparisons are on English / standard scripts, not noisy romanized text.
- **Choice:** the *extension* must be BPE (it has to merge into the base model's byte-level BPE). We still benchmark
  Unigram in Phase 1 as the "what if we started from scratch" comparison, and use its morphology fit as evidence.
- **Test:** same data, same vocab size, BPE vs Unigram vs WordPiece on all D1 metrics.

## D4. Which base tokenizer / model to extend?

- **Options:** Tekken (Mistral) · Llama 3 · Gemma · Qwen 2.5 · Sarvam-1.
- **Prior work on vocabulary extension:** Chinese-LLaMA (Cui 2023) added ~20k Chinese tokens to LLaMA; OpenHathi
  (Sarvam 2023) extended Llama-2 for Hindi incl. romanized Hindi (verify details); Tamil-LLaMA (Balachandran 2023).
  Embedding initialisation for new tokens: WECHSEL (Minixhofer 2022), FOCUS (Dobler & de Melo 2023), mean of
  sub-token embeddings (common baseline).
- **What it misses:** extensions target native script; romanized Dravidian with free spelling is not covered.
  Sarvam-1 is Indic-first but its romanized coverage is not separately reported (to measure in Phase 1).
- **Choice (proposed):** decide *after* Phase 1, picking the open base model whose tokenizer pays the highest Tenglish
  tax relative to its size (most room to help), with a small model trainable on Colab Pro (≈1–3B, e.g. Ministral/Llama
  3.2/Qwen 2.5). Tekken is preferred if results allow (relevant to Mistral).
- **Test:** before/after extension: D1 metrics + short continued pre-training + downstream BPC on held-out Tenglish.

## D5. Strategies to compare (Phase 2)

| Strategy | Prior work | What it misses | Keep because |
|---|---|---|---|
| S1 raw BPE/Unigram on Tenglish | standard | spelling variants split the vocab | the baseline |
| S2 normalise (phonetic key / phonokey) | text normalisation for SMS (Rafae 2015, clustering) | lossy, or extra side channel | tests "fix the input" |
| S3 transliterate → Telugu script → Telugu tokenizer | IndicXlit (Madhani 2023), Dakshina baselines (~32% word error, te) | errors propagate, English words mangled, user's text lost | strongest existing route |
| S4 language ID → route words | code-mix LID work (verify) | LID on short romanized words is error-prone | targets code-mixing directly |
| S5 BPE-dropout / robust training | Provilkov 2020 | doesn't change the vocabulary, only training | tests "fix the training" |
| S6 vocabulary extension of base LLM | Chinese-LLaMA, OpenHathi | not for free-spelling romanized text | **the deliverable** |

## D6. Candidate novel contributions (to pick 1–2)

| Idea | Closest prior | Gap it fills |
|---|---|---|
| A. Script-agnostic tokens (Telugu script and any romanization of a word → same tokens) | RomanSetu (one fixed romanization); IndicTrans shared script (verify) | real users mix scripts and spellings |
| B. Learned spelling clusters (from movie corpus + Dakshina lexicon) instead of hand rules | SMS normalisation by clustering (Rafae 2015) | no tokenizer learns variant clusters |
| C. Romanized-akshara units as minimal tokens | Indic akshara tokenizers (native script) | never done on romanized text |
| D. The Tenglish tax in $ / latency / context | Petrov 2023, Ahia 2023 | romanized varieties never measured |

**Tension to resolve:** A and C change the input (pre-tokenisation), while extension (D4) must stay compatible with
the base model. Option: ship them as the extension's *pre-tokenizer* plus new merges, and measure the compatibility cost.

## Phases

1. **Benchmark existing tokenizers** (Sarvam, frontier, Indic) on movie corpus + Dakshina + FLORES-200, full D1 panel, $ estimates.
2. **Strategies S1–S6** on the same panel; pick the novel angle(s).
3. **Extension + downstream test** on Colab Pro (continued pre-training of a small base model).
4. **Release** on Hugging Face + report.
