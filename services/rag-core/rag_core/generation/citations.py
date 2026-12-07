"""Citation guard: keep only citations that were actually retrieved."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag_core.ingest.chunking import normalize_section
from rag_core.retrieval.factory import Hit

_SUFFIXES = "ทวิ|ตรี|จัตวา|เบญจ|ฉ|สัตต|อัฏฐ|นว|ทศ"
_SECTION_RE = re.compile(rf"([0-9๐-๙]+(?:/[0-9๐-๙]+)?(?:\s*(?:{_SUFFIXES}))?)")


@dataclass(frozen=True)
class GuardResult:
    kept: list[Hit]
    dropped: list[str]


def extract_section(raw: str) -> str | None:
    """Pull the section id out of strings like 'มาตรา ๑๐๗๗' or 'ป.พ.พ. มาตรา 1077/1'."""
    m = _SECTION_RE.search(raw)
    return normalize_section(m.group(1)) if m else None


def guard_citations(cited: list[str], retrieved: list[Hit]) -> GuardResult:
    """Return retrieved hits that were cited, plus the cited strings that matched nothing.

    If the cited string also mentions a law name, only hits of that law match;
    otherwise every retrieved law with that section number matches.
    """
    kept: list[Hit] = []
    dropped: list[str] = []
    seen: set[tuple[str, str]] = set()
    for raw in cited:
        sec = extract_section(raw)
        matches = [h for h in retrieved if sec is not None and normalize_section(h.section) == sec]
        matches = [h for h in matches if h.law in raw] or matches
        if not matches:
            dropped.append(raw)
            continue
        for h in matches:
            if (h.law, h.section) not in seen:
                seen.add((h.law, h.section))
                kept.append(h)
    return GuardResult(kept=kept, dropped=dropped)
