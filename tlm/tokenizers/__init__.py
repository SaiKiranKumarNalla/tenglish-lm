"""Pluggable tokenizers for the tokenizer benchmark (see docs/TOKENIZERS.md).

    from tlm.tokenizers import get, list_names, build_from_config
"""
from . import extend, phonokey, pretrained, trainable  # noqa: F401  (importing registers the built-in schemes)
from .base import BaseTokenizer, Preprocessed, Tokenizer, get, list_names, register  # noqa: F401
from .config import load_tokenizer_config, instances  # noqa: F401
from .preprocess import Preprocessor, get_preprocessor, list_preprocessors, register_preprocessor  # noqa: F401
from .pretrained import TokenizerUnavailable  # noqa: F401
