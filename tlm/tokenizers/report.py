"""Markdown tables and plots for the tokenizer benchmark (plot style comes from tlm/plotstyle.py)."""
from __future__ import annotations

from tlm.plotstyle import INK2, SERIES, plt, save

VIEW_LABEL = {"en": "English", "te": "Telugu script", "cm": "code-mixed (Telugu script + English)", "canon": "canonical romanized",
              "noisy": "noisy romanized", "tenglish": "Tenglish (romanized code-mixed)", "human": "human romanized"}


def _f(x, nd=2, pct=False):
    if x is None:
        return "-"
    return f"{x * 100:.1f}%" if pct else f"{x:.{nd}f}"


def pivot(rows):
    """One record per (tokenizer, preprocessor) with its metrics by view."""
    out = {}
    for r in rows:
        out.setdefault((r["tokenizer"], r["preprocessor"]), {"r": r, "v": {}})["v"][r["view"]] = r
    return out


def to_markdown(rows, skipped, meta) -> str:
    pv = pivot(rows)
    order = sorted(pv, key=lambda k: (pv[k]["r"]["kind"] != "trained", k))
    L = [f"Mode: `{meta['mode']}`. Data: {meta['data']}. Spelling probes: {meta['consistency_probe_words']} words.", "",
         "### Efficiency and robustness", "",
         "Fertility = tokens per word (lower is better); consistency = chance-corrected token overlap between real "
         "spellings of one word (0 = no better than unrelated words, 1 = identical tokens); `-` = not applicable.", "",
         "| tokenizer | preprocessing | vocab | " + " | ".join(VIEW_LABEL[v].split(" (")[0] for v in meta["views"]) + " | consistency |",
         "|---|---|---:|" + "---:|" * len(meta["views"]) + "---:|"]
    for k in order:
        v, r = pv[k]["v"], pv[k]["r"]
        g = lambda name: _f(v[name]["fertility"]) if name in v else "-"  # noqa: E731
        cons = next((x.get("consistency_adj") for x in v.values() if x.get("consistency_adj") is not None), None)
        L.append(f"| {k[0]} | {k[1]} | {r['vocab_size']:,} | " + " | ".join(g(v) for v in meta["views"]) + f" | {_f(cons, 3)} |")
    for view in ("noisy", "tenglish", "human"):
        if not any(view in pv[k]["v"] for k in order):
            continue
        L += ["", f"### Quality metrics, {VIEW_LABEL[view]} view", "",
              "| tokenizer | preprocessing | chars/token | unknown tokens | round-trip | vocab used | Renyi eff. (a=2.5) | side pieces/word |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for k in order:
            x = pv[k]["v"].get(view)
            if x:
                L.append(f"| {k[0]} | {k[1]} | {_f(x['chars_per_token'])} | {_f(x['unk_rate'], pct=True)} | "
                         f"{_f(x['roundtrip'], pct=True)} | {_f(x['vocab_util'], pct=True)} | {_f(x['renyi_eff'], 3)} | "
                         f"{_f(x.get('side_per_word'))} |")
    if any(x.get("view") == "en" for x in rows):
        L += _cost_tables(pv, order, meta)
    L += _robustness_table(pv, order)
    notes = sorted({(k[0], pv[k]["r"].get("note")) for k in order if pv[k]["r"].get("note")})
    if notes:
        L += ["", "### Caveats", ""] + [f"- **{t}**: {n}" for t, n in notes]
    if skipped:
        L += ["", "### Skipped tokenizers", "", "| tokenizer | reason |", "|---|---|"]
        L += [f"| {s['tokenizer']} | {s['reason']} |" for s in skipped]
    return "\n".join(L) + "\n"


def _mid(rows, meta):
    """Trained tokenizers appear at several sizes; keep the middle size for the overview plots."""
    sizes = meta["vocab_sizes"]
    keep = sizes[len(sizes) // 2]
    ids = {r["tokenizer"] for r in rows}
    def ok(tid):
        base, _, tail = tid.rpartition("-")
        return not (tail.isdigit() and base and int(tail) != keep)
    return [r for r in rows if ok(r["tokenizer"])], keep


def make_plots(rows, meta, stem):
    rows_mid, keep = _mid(rows, meta)
    pv = pivot([r for r in rows_mid if r["preprocessor"] == "identity"])
    views = [v for v in ("te", "canon", "noisy", "human") if v in meta["views"]]
    ref = "noisy" if "noisy" in views else views[-1]
    names = sorted((k[0] for k in pv if ref in pv[k]["v"]), key=lambda n: pv[(n, "identity")]["v"][ref]["fertility"])
    if names:
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(names) + 1.6))
        h = 0.8 / len(views)
        for j, v in enumerate(views):
            ys = [i + (j - (len(views) - 1) / 2) * h for i in range(len(names))]
            vals = [pv[(n, "identity")]["v"].get(v, {}).get("fertility") for n in names]
            pts = [(y, x) for y, x in zip(ys, vals) if x is not None]
            ax.barh([p[0] for p in pts], [p[1] for p in pts], height=h * 0.92, color=SERIES[j], label=VIEW_LABEL[v])
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel("tokens per word, log scale (lower = better)")
        ax.set_title(f"Fertility by tokenizer and text view (trained ones at vocab {keep})")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07 - 0.2 / max(len(names), 1)), ncol=len(views))
        save(fig, f"{stem}_fertility")

    # Efficiency vs robustness: the noisy view, with and without the phonetic key
    pv_all = pivot(rows_mid)
    pts = [(k, v["v"][ref]) for k, v in pv_all.items() if ref in v["v"] and v["v"][ref]["consistency"] is not None]
    if pts:
        fig, ax = plt.subplots(figsize=(12, 7.5))
        placed = []

        def label(x, y, text):
            """Put the text at the first of several offsets that does not overlap an earlier label."""
            px, py = ax.transData.transform((x, y))
            w = 5.2 * len(text)
            for dx, dy in [(6, 4), (6, -11), (6, 16), (6, -22), (-w - 6, 4), (-w - 6, -11), (6, 28), (6, -33)]:
                box = (px + dx, py + dy, px + dx + w, py + dy + 10)
                if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                    break
            placed.append(box)
            ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx * 0.72, dy * 0.72), fontsize=7, color=INK2)

        ax.set_xscale("log")
        fig.canvas.draw()
        for (tid, p), m in sorted(pts, key=lambda t: t[1]["fertility"]):
            col = SERIES[1] if m["kind"] == "pretrained" else SERIES[0]
            ax.scatter(m["fertility"], m["consistency"], s=55, color=col, marker="o" if p == "identity" else "D",
                       edgecolor="#fcfcfb", linewidth=1.5, zorder=3)
            label(m["fertility"], m["consistency"], tid if p == "identity" else f"{tid}+{p}")
        ax.set_xlabel(f"tokens per word, {VIEW_LABEL[ref]} (lower = more efficient)")
        ax.set_ylabel("token overlap between spellings (higher = more robust)")
        ax.set_title("Efficiency vs robustness (blue trained, orange pretrained, diamond = phonetic key)")
        save(fig, f"{stem}_frontier")

    # Vocabulary-size trade-off for the schemes that have a vocabulary
    sweep = [s for s in meta.get("sweep_schemes", []) if any(r["scheme"] == s for r in rows)]
    if sweep and len(meta["vocab_sizes"]) > 1 and ref != "te":
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for j, s in enumerate(sweep[:4]):
            pts = sorted((r["vocab_size"], r["fertility"], r["consistency"]) for r in rows
                         if r["scheme"] == s and r["view"] == ref and r["preprocessor"] == "identity")
            if pts:
                axes[0].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=SERIES[j], label=s)
                axes[1].plot([p[0] for p in pts], [p[2] for p in pts], marker="o", color=SERIES[j], label=s)
        for ax, yl, t in [(axes[0], "tokens per word", "Efficiency: bigger vocab = fewer tokens"),
                          (axes[1], "token overlap between spellings", "Robustness: bigger vocab = spellings drift apart")]:
            ax.set_xscale("log")
            ax.set_xlabel("actual vocabulary size")
            ax.set_ylabel(yl)
            ax.set_title(t)
            ax.legend()
        save(fig, f"{stem}_vocab_tradeoff")

    # Information-theoretic quality on the hardest view
    qv = "human" if "human" in views else ref
    names = [k[0] for k in pv if qv in pv[k]["v"]]
    if names:
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.4 * len(names) + 1.8), sharey=True)
        for ax, key, title in [(axes[0], "renyi_eff", "Renyi efficiency (a=2.5, higher = more evenly used)"),
                               (axes[1], "roundtrip", "Round-trip fidelity (decode(encode(x)) = x)")]:
            vals = [pv[(n, "identity")]["v"][qv][key] for n in names]
            ax.barh(range(len(names)), [v or 0 for v in vals], color=SERIES[0], height=0.65)
            ax.set_title(title, fontsize=10)
        axes[0].set_yticks(range(len(names)), names)
        axes[0].invert_yaxis()
        axes[1].set_xlim(0, 1.05)
        fig.suptitle(f"{VIEW_LABEL[qv]} view", x=0.01, ha="left", fontsize=9, color=INK2)
        save(fig, f"{stem}_quality")


def _cost_tables(pv, order, meta, context=128_000):
    """The tax: tokens for the same sentences relative to English, and what that means for context and cost."""
    views = [v for v in ("te", "cm", "tenglish") if v in meta["views"]]
    L = ["", "### The Tenglish tax: same sentences, tokens relative to English", "",
         "Premium = tokens(view) / tokens(English) on the same test sentences (Petrov et al. 2023). It is also the cost "
         "multiplier for per-token API pricing and the latency multiplier for generation. Context = how many English-"
         f"equivalent sentences fit in a {context // 1000}k-token window, relative to English (1.00 = same as English). "
         "The Tenglish view is a paraphrase, not word-for-word, so its premium is approximate.", "",
         "| tokenizer | " + " | ".join(f"{VIEW_LABEL[v].split(' (')[0]} premium" for v in views)
         + " | " + " | ".join(f"{VIEW_LABEL[v].split(' (')[0]} context" for v in views) + " |",
         "|---|" + "---:|" * (2 * len(views))]
    rows = []
    for k in order:
        v = pv[k]["v"]
        if k[1] != "identity" or "en" not in v:
            continue
        en = v["en"]["n_tokens"]
        prem = [v[x]["n_tokens"] / en if x in v else None for x in views]
        rows.append((prem[0] or 99, k[0], prem))
    for _, name, prem in sorted(rows):
        L.append(f"| {name} | " + " | ".join(f"{p:.2f}x" if p else "-" for p in prem) + " | "
                 + " | ".join(f"{1 / p:.2f}" if p else "-" for p in prem) + " |")
    return L


def _robustness_table(pv, order):
    rows = [(k, x) for k in order for x in [pv[k]["v"].get("human") or pv[k]["v"].get("tenglish")]
            if x and x.get("consistency_adj") is not None]
    if not rows:
        return []
    L = ["", "### Spelling robustness (real spelling variants, Dakshina lexicon)", "",
         "| tokenizer | preprocessing | raw overlap | chance overlap | **corrected** | identical tokens | ms / 1k words |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for k, x in sorted(rows, key=lambda t: -t[1]["consistency_adj"]):
        L.append(f"| {k[0]} | {k[1]} | {_f(x['consistency'], 3)} | {_f(x['consistency_chance'], 3)} | "
                 f"**{_f(x['consistency_adj'], 3)}** | {_f(x['consistency_exact'], pct=True)} | {_f(x.get('ms_per_kword'), 1)} |")
    return L
