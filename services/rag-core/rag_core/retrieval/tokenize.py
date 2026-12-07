"""Thai tokenization for BM25."""

from __future__ import annotations


def thai_tokenize(text: str) -> list[str]:
    """Word-segment with PyThaiNLP newmm, dropping whitespace tokens."""
    from pythainlp.tokenize import word_tokenize

    return [t for t in word_tokenize(text, engine="newmm") if t.strip()]
