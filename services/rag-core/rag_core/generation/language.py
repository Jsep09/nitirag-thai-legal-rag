"""Question language detection (Thai vs English) shared by query prep and answer generation."""

from __future__ import annotations

from typing import Literal

Language = Literal["th", "en"]

THAI_RATIO_THRESHOLD = 0.2


def _is_thai(ch: str) -> bool:
    return "฀" <= ch <= "๿"


def detect_language(text: str) -> Language:
    """'th' if Thai characters are >= 20% of the letters, else 'en'.

    Digits, punctuation and whitespace are ignored; text without letters is 'en'.
    """
    letters = [c for c in text if c.isalpha() or _is_thai(c)]
    if not letters:
        return "en"
    thai = sum(1 for c in letters if _is_thai(c))
    return "th" if thai / len(letters) >= THAI_RATIO_THRESHOLD else "en"
