# phonokey: a lossless, spelling-robust tokenizer

**Problem.** People type romanized Telugu with no fixed spelling (`yenti`, `enti`, `yentii` are one word). Subword
tokenizers give each spelling different tokens, so a model sees one word as many. The project's phonetic key fixes this
by rewriting every spelling to one form before tokenizing, but it is **lossy**: on real human typing it changes 52% of
words (347/662) and only 10 of 95 sentences can be recovered. Anything downstream that needs the user's actual text
(display, copy-back, generation that mirrors the user's style) breaks.

**Idea.** Split what a tokenizer emits into two streams:

| stream | carries | property |
|---|---|---|
| content | the phonetic key, tokenized by any inner scheme (BPE, WordPiece, ...) | identical for every spelling of a word |
| side | sparse `(word, spelling)` pieces, only where the spelling is not the default | small, closed vocabulary |

Side pieces, from cheapest to most expensive:

- nothing at all: the word uses the most frequent spelling seen in training for its key
- `⟦i:r` (rank): the r-th most frequent known spelling
- `⟦i+k@1`, `⟦i~v>w@2`, `⟦i-1@4` (edits): an unseen spelling, rebuilt from its key with insert / replace / delete
  operations. This generalises to words never seen in training and keeps the side vocabulary closed
  (112 distinct edit types on the public test set) instead of storing words literally.
- `⟦i^`: capitalised word. Mixed-case words (`BRO`) are the only literal pieces.

```text
"Nuvvu ekkada unnav ra"
content: ▁n uvu ▁ek ada ▁un av ▁ra            (same for nuvu / nuwwu / nuvvu ...)
side:    ⟦0+v@3  ⟦0^  ⟦1+k@1  ⟦2+n@1           (restores nuvvu, Capital, ekkada, unnav)
decode → "Nuvvu ekkada unnav ra"               exact
```

## Results (public data: 205 train / 95 test sentences, real human typing view)

| tokenizer | tokens/word | spelling consistency | exact round-trip vs original text | side pieces/word |
|---|---:|---:|---:|---:|
| spm_bpe-1000 (raw) | 3.80 | 0.368 | 100% | – |
| spm_bpe-1000 + phonetic key | 3.44 | 0.679 | **11%** (10/95) | – |
| **phonokey-1000** (spm_bpe inside) | 4.12 | **0.679** | **100%** (95/95) | 0.68 |
| wordpiece-1000 (raw) | 3.71 | 0.396 | 99% | – |
| **phonokey_wp-1000** (wordpiece inside) | 4.06 | **0.685** | 99%* | 0.68 |
| gpt2 (50k) | 3.71 | 0.391 | 100% | – |
| sarvam-1 (68k) | 4.21 | 0.464 | 100% | – |

\* bounded by the inner tokenizer's own round-trip. "Round-trip" for the plain key in the main benchmark table is measured
against the *keyed* text; against the original text it is 11%.

**Reading it:** phonokey keeps all of the phonetic key's robustness (consistency 0.68, 1.8x raw BPE and above every
pretrained tokenizer except sarvam-1+key) and gets back **exact** text, for about 8% more tokens than raw BPE. Unlike a
lossy normaliser, the price of robustness is visible and measurable: 0.68 side pieces per word.

Full tables: [results/tokbench_phonokey.md](results/tokbench_phonokey.md). Plots: `plots/tokbench_phonokey_*.png`.
Code: [tlm/tokenizers/phonokey.py](../tlm/tokenizers/phonokey.py) (~150 lines). Tests: `tests/test_tokenizers.py`
(edit-op property test over 2,000 random pairs, losslessness, content-stream identity across spellings).

## Limits and what would change the numbers

- **The spelling table is learned from 205 sentences**, mostly synthetic spellings. With the full movie corpus, more
  words resolve to rank 0 (free), so side cost should fall; the edit fallback means it degrades gracefully, never fails.
- **Side cost is counted per piece, not per bit.** A model with separate content/side embeddings (or a side head) would pay
  much less than a full token for `⟦0^`. Measuring bits per word is the fairer next metric.
- **Positions are explicit** (`⟦i...`). Interleaving side pieces right after their word would drop the index.
- **Not yet tested inside a model.** The real question is whether a small LM trained on the content stream learns faster
  and generalises across spellings (README, Next #4).

```bash
python bench/tokenizers.py --data public --tokenizers spm_bpe,wordpiece,phonokey,phonokey_wp,gpt2,sarvam-1,muril \
  --vocab-sizes 1000,2000 --out-name tokbench_phonokey
```
