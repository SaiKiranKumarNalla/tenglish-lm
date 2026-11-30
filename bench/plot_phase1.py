"""Phase 1 figures from a tokbench_open_*.json: the Tenglish tax and the cost-vs-robustness trade-off."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tlm.plotstyle import INK2, SERIES, plt, save  # noqa: E402

src = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/results/tokbench_open_v1.json")
rows = json.load(open(src))["rows"]
stem = src.stem
R = {}
for r in rows:
    R.setdefault((r["tokenizer"], r["preprocessor"]), {})[r["view"]] = r

# 1) Tax: premium vs English for Telugu script, code-mixed, Tenglish (pretrained tokenizers with an English view)
tax = sorted(((t, v["te"]["n_tokens"] / v["en"]["n_tokens"], v["cm"]["n_tokens"] / v["en"]["n_tokens"],
               v["tenglish"]["n_tokens"] / v["en"]["n_tokens"]) for (t, p), v in R.items()
              if p == "identity" and {"en", "te", "cm", "tenglish"} <= v.keys()), key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(8, 4.2))
y = range(len(tax))
h = 0.26
for i, (lab, col) in enumerate([("Telugu script", SERIES[0]), ("code-mixed", SERIES[3]), ("Tenglish", SERIES[1])]):
    ax.barh([k + (1 - i) * h for k in y], [x[1 + i] for x in tax], height=h, color=col, label=lab)
ax.axvline(1, color=INK2, lw=1, ls="--")
ax.set_yticks(list(y), [x[0] for x in tax])
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10], ["1x", "2x", "5x", "10x"])
ax.set_xlabel("tokens relative to English, same sentences (log scale)")
ax.set_title("The Tenglish tax: what the same sentence costs in each form")
ax.legend(frameon=False, loc="lower right")
save(fig, f"{stem}_tax")

# 2) Trade-off: cost (fertility on human typing) vs robustness (chance-corrected consistency).
# Each tokenizer is drawn twice: as-is (circle) and with the phonetic key (diamond), joined by an arrow.
pts = {}
for (t, p), v in R.items():
    x = v.get("human")
    if x and x.get("consistency_adj") is not None:
        pts.setdefault("char/byte" if t in ("char", "byte") else t, {})[p] = (x["fertility"], x["consistency_adj"])
fig, ax = plt.subplots(figsize=(8.5, 5.2))
for t, d in pts.items():
    if "identity" in d and "phonetic" in d:
        ax.annotate("", xy=d["phonetic"], xytext=d["identity"],
                    arrowprops=dict(arrowstyle="->", color="#c9c7c0", lw=1), zorder=1)
    if "identity" in d:
        ax.scatter(*d["identity"], s=42, color=SERIES[0], zorder=3)
    if "phonetic" in d:
        ax.scatter(*d["phonetic"], s=42, color=SERIES[1], marker="D", zorder=3)
# label the as-is points only, nudging neighbours apart vertically
lab = sorted(((d["identity"], t) for t, d in pts.items() if "identity" in d), key=lambda z: (z[0][1], z[0][0]))
last_y = -1
for (fx, fy), t in lab:
    ty = max(fy, last_y + 0.022)
    ax.annotate(t, (fx, fy), xytext=(fx * 1.012, ty - 0.008), fontsize=7.5, color=INK2)
    last_y = ty
ax.set_xlabel("tokens per word on real human typing (lower = cheaper)")
ax.set_ylabel("spelling robustness (chance-corrected, higher = better)")
ax.set_title("Cost vs spelling robustness: no tokenizer is both cheap and robust")
ax.scatter([], [], color=SERIES[0], label="as-is")
ax.scatter([], [], color=SERIES[1], marker="D", label="+ phonetic key (arrow)")
ax.legend(frameon=False, loc="center right")
save(fig, f"{stem}_tradeoff")
