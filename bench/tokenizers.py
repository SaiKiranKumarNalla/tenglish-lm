"""Tokenizer benchmark: any tokenizers x preprocessors x text views, with standard and project metrics.

    python bench/tokenizers.py --data public                       # works out of the box
    python bench/tokenizers.py --data public --tokenizers spm_bpe,gpt2,sarvam-1 --preprocessors identity,phonetic
    python bench/tokenizers.py --data corpus                       # needs data/romanized/{train,test}.jsonl

Views: te (Telugu script), canon (canonical romanized), noisy (synthetic romanized), human (real typing, Dakshina).
Writes docs/results/tokbench_<mode>.{json,md} and docs/plots/tokbench_<mode>_*.png. See docs/TOKENIZERS.md.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# This file is named tokenizers.py: drop its own folder from sys.path so `import tokenizers` is the
# Hugging Face library, not this script.
sys.path[:] = [str(ROOT)] + [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import yaml  # noqa: E402

from tlm.tokenizers import (Preprocessed, TokenizerUnavailable, get, get_preprocessor,  # noqa: E402
                            instances, load_tokenizer_config)
from tlm.tokenizers.data import LATIN_VIEWS, NATIVE_VIEWS, VIEWS, load  # noqa: E402
from tlm.tokenizers.metrics import consistency_report, probe_words, spelling_variants, view_metrics  # noqa: E402
from tlm.tokenizers.report import make_plots, to_markdown  # noqa: E402

RES = ROOT / "docs" / "results"


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["public", "corpus", "open"], default="public")
    ap.add_argument("--tokenizers", default="all",
                    help="comma list of ids (spm_bpe-1000), scheme keys (spm_bpe), or groups: all, trainable, pretrained")
    ap.add_argument("--preprocessors", default=None, help="comma list; default from configs/bench.yaml")
    ap.add_argument("--views", default=None, help=f"comma list of {VIEWS}")
    ap.add_argument("--vocab-sizes", default=None, help="comma list; overrides configs/bench.yaml for this mode")
    ap.add_argument("--config", default=str(ROOT / "configs" / "bench.yaml"))
    ap.add_argument("--tokenizer-config", default=None)
    ap.add_argument("--out-name", default=None, help="output file stem (default tokbench_<mode>)")
    ap.add_argument("--no-plots", action="store_true")
    return ap.parse_args()


def _keys(s):
    return {s["id"], s["id"].rsplit("-", 1)[0], s["scheme"], s["kind"]}


def select(specs, wanted: str):
    if wanted == "all":
        return specs
    keys = [w.strip() for w in wanted.split(",") if w.strip()]
    missing = [k for k in keys if not any(k in _keys(s) for s in specs)]
    if missing:
        raise SystemExit(f"unknown tokenizer(s): {missing}. Known ids: {', '.join(s['id'] for s in specs)}")
    return [s for s in specs if any(k in _keys(s) for k in keys)]


def main():
    a = parse()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    mode_cfg = cfg["modes"][a.data]
    views = (a.views.split(",") if a.views else cfg["views"])
    pres = (a.preprocessors.split(",") if a.preprocessors else cfg["preprocessors"])
    sizes = [int(v) for v in a.vocab_sizes.split(",")] if a.vocab_sizes else mode_cfg["vocab_sizes"]
    alpha = cfg.get("renyi_alpha", 2.5)
    for v in views:
        assert v in VIEWS, f"unknown view {v}"
    ds = load(a.data, mode_cfg)
    views = [v for v in views if ds.test.get(v)]
    latin_views = [v for v in views if v in LATIN_VIEWS]
    print(f"data={a.data} {ds.info} views={views} preprocessors={pres}")

    ccfg = cfg["consistency"]
    variants = ds.variants or spelling_variants(probe_words(ds.test["te"], ccfg["max_words"]), ccfg["n_variants"], ccfg["seed"])
    print(f"consistency probes: {len(variants)} words")

    specs = select(instances(load_tokenizer_config(a.tokenizer_config), sizes), a.tokenizers)
    workdir = ROOT / "data" / "tok" / "bench" / a.data
    rows, skipped = [], []
    s_note = {s["id"]: s["options"].pop("note", None) for s in specs}   # caveats shown in the report

    def evaluate(tok, tid, kind, scheme, pre_name, view_list, with_cons):
        cons = consistency_report(tok, variants) if with_cons else {}
        for v in view_list:
            m = view_metrics(tok, ds.test[v], alpha)
            if m:
                rows.append({"tokenizer": tid, "kind": kind, "scheme": scheme, "family": tok.family,
                             "preprocessor": pre_name, "view": v, "vocab_size": tok.vocab_size,
                             "note": s_note.get(tid), **{k: (x if v in LATIN_VIEWS else None) for k, x in cons.items()},
                             **m})

    for s in specs:
        t0 = time.time()
        try:
            if s["kind"] == "pretrained":
                base = get(s["scheme"])(s["repo"], name=s["id"], **s["options"])
                for p in pres:
                    native = [v for v in views if v in NATIVE_VIEWS]
                    if p == "identity" and native:
                        evaluate(base, s["id"], "pretrained", s["scheme"], p, native, False)
                    evaluate(Preprocessed(base, get_preprocessor(p)), s["id"], "pretrained", s["scheme"], p, latin_views, True)
            else:
                build = get(s["scheme"])
                vs = s["vocab_size"] or 10**6
                opts = dict(s["options"])
                only = opts.pop("preprocessors", None)          # e.g. phonokey applies the key itself
                kw = {"workdir": workdir, **opts}
                if "te" in views and "te" in s["scripts"]:
                    tok = build(ds.train_te, vs, name=f"{s['id']}-te", **kw)
                    evaluate(tok, s["id"], "trained", s["scheme"], "identity", ["te"], False)
                for p in [p for p in pres if not only or p in only] if latin_views and "latin" in s["scripts"] else []:
                    pre = get_preprocessor(p)
                    tok = build([pre(x) for x in ds.train_latin], vs, name=f"{s['id']}-{p}".replace("+", "_"), **kw)
                    evaluate(Preprocessed(tok, pre), s["id"], "trained", s["scheme"], p, latin_views, True)
            print(f"  ok   {s['id']:<22} {time.time() - t0:5.1f}s")
        except TokenizerUnavailable as e:
            skipped.append({"tokenizer": s["id"], "reason": str(e)})
            print(f"  SKIP {s['id']:<22} {e}")

    RES.mkdir(parents=True, exist_ok=True)
    stem = a.out_name or f"tokbench_{a.data}"
    meta = {"mode": a.data, "data": ds.info, "views": views, "preprocessors": pres, "vocab_sizes": sizes,
            "renyi_alpha": alpha, "consistency_probe_words": len(variants), "sweep_schemes": cfg.get("sweep_schemes", [])}
    json.dump({"meta": meta, "rows": rows, "skipped": skipped}, open(RES / f"{stem}.json", "w"), indent=1)
    (RES / f"{stem}.md").write_text(to_markdown(rows, skipped, meta), encoding="utf-8")
    print("wrote", RES / f"{stem}.json", "and .md")
    if not a.no_plots:
        make_plots(rows, meta, stem)


if __name__ == "__main__":
    main()
