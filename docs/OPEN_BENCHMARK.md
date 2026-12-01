# Open-data benchmark: how tokenizers handle Telugu, code-mixed Telugu and Tenglish

**Data (open licences only):** 2,000 held-out IndicCMix Telugu sentences (MIT), each as English, Telugu script,
code-mixed (Telugu script + English words) and Tenglish; 2,000 human-romanized Dakshina sentences and 1,500 Telugu
words with several real human spellings (CC BY-SA). Results: [results/tokbench_open_v1.md](results/tokbench_open_v1.md).
Reproduce: `python bench/tokenizers.py --data open --preprocessors identity,phonetic --out-name tokbench_open_v1`
then `python bench/plot_phase1.py`.

## Findings

**1. The tax is real, and romanizing escapes most of it.** Same sentences, tokens relative to English:
GPT-4 pays 11.2x for Telugu script but 1.5x for Tenglish; Mistral Tekken 3.0x vs 1.4x; GPT-4o 2.7x vs 1.4x.
In a 128k context, a Telugu-script user of GPT-4 fits 0.09x as much as an English user; in Tenglish 0.68x.

![tax](plots/tokbench_open_v1_tax.png)

**2. Indic tokenizers win on Telugu script and lose their lead on Tenglish.** Sarvam-1 is among the best on Telugu
script (1.6x) but the most expensive on Tenglish (1.5x; 4.2 tokens/word on real human typing vs 3.0–3.4 for
frontier tokenizers). Romanized Telugu is a gap even for India-focused tokenizers.

**3. No tokenizer is spelling-robust.** Two real spellings of one word (Dakshina lexicon) never get identical tokens
(0% for every subword tokenizer). Chance-corrected overlap is 0.18–0.38. Sarvam-1 is the most robust subword
tokenizer (0.38).

**4. Normalising spelling helps every tokenizer on both axes.** The phonetic key raises robustness to 0.52–0.61 and
makes 40% of spelling pairs identical, while also *reducing* tokens per word. It is lossy, which motivated
the lossless [`phonokey`](PHONOKEY.md) design. Character/byte models are the most robust (0.77–0.79) but cost about 3x the tokens.

![trade-off](plots/tokbench_open_v1_tradeoff.png)

**5. Synthetic Tenglish understates the real cost.** IndicCMix Tenglish takes 1.35–2.4 tokens/word; real human
typing (Dakshina) takes 2.6–4.2. Evaluating only on LLM-generated text would make tokenizers look better than they are.

## Method notes and caveats
- Spelling consistency is **chance-corrected** (kappa-style) against spellings of unrelated words, because raw
  overlap rewards very short pieces. The correction matters for char/byte (chance 0.26), not for subwords (~0.01).
- The Tenglish view of IndicCMix is a paraphrase, not word-for-word, so its premium is approximate; Telugu-script
  and code-mixed premiums are exact.
- spearindic was trained on IndicCMix, so only its human-typing numbers are trustworthy.
- Llama 3.2, Gemma 3 and Aya are not yet included (gated licences). Speed (ms per 1k words) includes Python overhead.
- Our own 8k BPE/Unigram are trained on IndicCMix train, so they are in-domain references, not fair competitors.
- Downstream small-LM bits-per-character comparison across six lossless tokenizers: `bench/lm_prep.py`, `bench/lm_train.py`, and [results/phase3/lm_results.json](results/phase3/lm_results.json).
