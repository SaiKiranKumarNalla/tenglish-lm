"""Live tokenizer playground: type Tenglish (or Telugu) and watch every tokenizer split it as you type.

    python bench/playground.py                         # trained models from data/tok/bench/public + a few pretrained
    python bench/playground.py --mode corpus           # the tokenizers trained on the movie corpus (after a corpus run)
    python bench/playground.py --pretrained gpt2,muril,sarvam-1 --port 8765

Opens http://localhost:8765. Runs locally only; nothing is sent anywhere. Pretrained tokenizers load their
tokenizer files from the Hugging Face cache (downloaded on first use, no model weights).

Typed in English letters, each tokenizer is shown on the raw text and on the phonetic key. Typed in Telugu
script, the page also makes 6 realistic romanized spellings with tlm/romanizer.py and shows how many
distinct token sequences each tokenizer produces for them (1 would be perfectly spelling-robust).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# This folder holds tokenizers.py: keep it off sys.path so `import tokenizers` is the Hugging Face library.
sys.path[:] = [str(ROOT)] + [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import argparse  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import webbrowser  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402
from urllib.parse import parse_qs, urlparse  # noqa: E402

from tlm.romanizer import TELUGU_WORD, romanize  # noqa: E402
from tlm.tokenizers import TokenizerUnavailable, get, get_preprocessor  # noqa: E402
from tlm.tokenizers.trainable import SentencePieceTok  # noqa: E402

PAGE = (Path(__file__).with_name("playground.html")).read_text(encoding="utf-8")


def load_tokenizers(mode: str, pretrained: list[str]):
    """Returns [(label, tokenizer, preprocessor_name)]. Trained SentencePiece models are paired with the
    preprocessing they were trained on; pretrained ones are shown both raw and on the phonetic key."""
    import sentencepiece as spm
    out = []
    for f in sorted((ROOT / "data" / "tok" / "bench" / mode).glob("*.model")):
        stem = f.stem                                   # e.g. spm_bpe-1000-phonetic
        pre = stem.rsplit("-", 1)[-1]
        if pre not in ("identity", "phonetic", "te"):
            continue
        sp = spm.SentencePieceProcessor(model_file=str(f))
        out.append((stem, SentencePieceTok(sp, stem, "sentencepiece"), "identity" if pre == "te" else pre))
    for name in pretrained:
        try:
            tok = get("hf_auto")(REPOS.get(name, name), name=name)
        except TokenizerUnavailable as e:
            print(f"  skip {name}: {e}")
            continue
        out += [(name, tok, "identity"), (f"{name}+phonetic", tok, "phonetic")]
    return out


REPOS = {"gpt2": "gpt2", "sarvam-1": "sarvamai/sarvam-1", "muril": "google/muril-base-cased",
         "mt5": "google/mt5-small", "xlm-r": "FacebookAI/xlm-roberta-base", "qwen2.5": "Qwen/Qwen2.5-0.5B",
         "indicbert-v2": "ai4bharat/IndicBERTv2-MLM-only", "bloom": "bigscience/bloom-560m"}


def analyse(text: str, toks) -> dict:
    is_te = bool(TELUGU_WORD.search(text))
    variants = []
    if is_te:
        variants = [romanize(text, canonical=True)] + [romanize(text, random.Random(k)) for k in range(5)]
    rows = []
    for label, tok, pre_name in toks:
        trained_te = label.endswith("-te")
        if is_te != trained_te and not tok.is_pretrained:
            continue                                    # Telugu-script models only for Telugu input, and vice versa
        pre = get_preprocessor(pre_name)
        if is_te and pre_name != "identity":
            continue
        pieces = tok.encode(pre(text)) if text.strip() else []
        row = {"label": label, "pre": pre_name, "input": pre(text), "pieces": pieces, "n": len(pieces),
               "words": max(1, len(text.split()))}
        rows.append(row)
    # Spelling robustness on the romanized variants (Latin-script tokenizers only).
    robust = []
    if variants:
        for label, tok, pre_name in toks:
            if label.endswith("-te"):
                continue
            pre = get_preprocessor(pre_name)
            seqs = [tuple(tok.encode(pre(v))) for v in variants]
            robust.append({"label": label, "distinct": len(set(seqs)), "of": len(seqs),
                           "keys": len({pre(v) for v in variants}),
                           "mean_tokens": round(sum(map(len, seqs)) / len(seqs), 1)})
    return {"script": "te" if is_te else "latin", "phonetic": get_preprocessor("phonetic")(text),
            "variants": variants, "rows": rows, "robust": robust}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["public", "corpus"], default="public")
    ap.add_argument("--pretrained", default="gpt2,muril,sarvam-1", help="comma list (names above or HF repos); '' for none")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    toks = load_tokenizers(a.mode, [p for p in a.pretrained.split(",") if p])
    if not toks:
        sys.exit(f"no tokenizers found: run  python bench/tokenizers.py --data {a.mode}  first")
    print(f"loaded {len(toks)} tokenizer views")

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/api":
                text = parse_qs(u.query).get("q", [""])[0][:400]
                body, ctype = json.dumps(analyse(text, toks), ensure_ascii=False), "application/json"
            elif u.path == "/":
                body, ctype = PAGE, "text/html"
            else:
                self.send_error(404)
                return
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://localhost:{a.port}"
    print("playground at", url, "(Ctrl+C to stop)")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
