"""Read configs/tokenizers.yaml into a flat list of tokenizer specs.

    trainable:
      spm_bpe:  {vocab_sizes: [1000, 4000]}      # scheme defaults to the key; sizes default to the mode's list
      char:     {vocab_sizes: null}              # no vocabulary size to sweep
      akshara:  {scripts: [te]}                  # train/evaluate on Telugu script only (te | latin)
    pretrained:
      gpt2:     {repo: gpt2}
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZERS = ROOT / "configs" / "tokenizers.yaml"


def load_tokenizer_config(path=None) -> dict:
    with open(path or DEFAULT_TOKENIZERS, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def instances(cfg: dict, default_vocab_sizes: list[int]) -> list[dict]:
    """Flat specs: {"id", "kind": trainable|pretrained, "scheme", "vocab_size", "repo", "options"}."""
    out = []
    for key, spec in (cfg.get("trainable") or {}).items():
        spec = spec or {}
        sizes = spec["vocab_sizes"] if "vocab_sizes" in spec else default_vocab_sizes
        for v in (sizes or [None]):
            out.append({"id": f"{key}-{v}" if v else key, "kind": "trainable", "scheme": spec.get("scheme", key),
                        "vocab_size": v, "scripts": spec.get("scripts", ["te", "latin"]), "options": spec.get("options", {}) or {}})
    for key, spec in (cfg.get("pretrained") or {}).items():
        out.append({"id": key, "kind": "pretrained", "scheme": spec.get("scheme", "hf_auto"),
                    "repo": spec["repo"], "options": spec.get("options", {}) or {}})
    return out
