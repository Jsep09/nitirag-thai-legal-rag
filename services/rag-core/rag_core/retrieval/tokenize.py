"""Thai tokenization for BM25."""

from __future__ import annotations

import re
import unicodedata

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_SECTION_RE = re.compile(r"(มาตรา\s*\d+(?:/\d+)?)")


def thai_tokenize(text: str) -> list[str]:
    """Word-segment with PyThaiNLP newmm, dropping whitespace tokens."""
    from pythainlp.tokenize import word_tokenize

    return [t for t in word_tokenize(text, engine="newmm") if t.strip()]


def _is_noise(tok: str) -> bool:
    """True for tokens made only of punctuation, symbols, separators or control chars."""
    return all(unicodedata.category(c)[0] in "PSZC" for c in tok)


def _strip_edges(tok: str) -> str:
    """Trim leading/trailing punctuation/symbols/separators (keeps inner ones, e.g. '1/1')."""
    i, j = 0, len(tok)
    while i < j and unicodedata.category(tok[i])[0] in "PSZC":
        i += 1
    while j > i and unicodedata.category(tok[j - 1])[0] in "PSZC":
        j -= 1
    return tok[i:j]


def clean_tokenize(text: str) -> list[str]:
    """newmm plus: Thai digits -> ASCII, lowercase Latin, drop pure punctuation/whitespace,
    and keep 'มาตรา'+number (e.g. 'มาตรา 420', 'มาตรา ๔๒๐') as the single token 'มาตรา420'."""
    text = text.translate(_THAI_DIGITS).lower()
    out: list[str] = []
    for part in _SECTION_RE.split(text):
        if not part:
            continue
        if part.startswith("มาตรา") and _SECTION_RE.fullmatch(part):
            out.append("".join(part.split()))
        else:
            out.extend(t for t in map(_strip_edges, thai_tokenize(part)) if t and not _is_noise(t))
    return out


TOKENIZERS = {"newmm": thai_tokenize, "newmm_clean": clean_tokenize}


def get_tokenizer(name: str):
    try:
        return TOKENIZERS[name]
    except KeyError:
        raise ValueError(
            f"unknown bm25 tokenizer {name!r}; expected {sorted(TOKENIZERS)}"
        ) from None
