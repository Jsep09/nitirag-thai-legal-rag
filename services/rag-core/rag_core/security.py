"""Service-to-service auth and log scrubbing. Nothing here ever logs a secret."""

from __future__ import annotations

import hmac
import logging
import re
from collections.abc import Iterable

from fastapi import HTTPException, Request

REDACTED = "[REDACTED]"
_SK_RE = re.compile(r"sk-[A-Za-z0-9_\-]{10,}")
_HEADER_RE = re.compile(
    r"(?i)(authorization|x-internal-token)([\"'\s:=\]\)]+)(bearer\s+)?[^\s\"',;}\]\)]+"
)


def scrub(text: str, secrets: Iterable[str] = ()) -> str:
    # Longest first so a secret containing another is fully removed.
    for secret in sorted((s for s in secrets if s), key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    text = _SK_RE.sub(REDACTED, text)
    return _HEADER_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)


class ScrubFilter(logging.Filter):
    def __init__(self, secrets: Iterable[str] = ()):
        super().__init__()
        self.secrets = [s for s in secrets if s]

    def _clean(self, value: object) -> object:
        # Keep numbers as numbers so %d-style formats (uvicorn's access log) still work.
        if isinstance(value, (int, float)) or value is None:
            return value
        return scrub(str(value), self.secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        # Scrub msg and each arg separately: collapsing them into one string breaks
        # formatters that read record.args (e.g. uvicorn.logging.AccessFormatter).
        if isinstance(record.msg, str):
            record.msg = scrub(record.msg, self.secrets)
        if isinstance(record.args, tuple):
            record.args = tuple(self._clean(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: self._clean(v) for k, v in record.args.items()}
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = scrub(record.exc_text, self.secrets)
        return True


def install_scrubber(secrets: Iterable[str] = ()) -> ScrubFilter:
    """Attach to every handler of the root and uvicorn loggers (filters on loggers
    do not apply to records propagated from children, handlers do)."""
    flt = ScrubFilter(secrets)
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        for old in [f for f in logger.filters if isinstance(f, ScrubFilter)]:
            logger.removeFilter(old)
        logger.addFilter(flt)
        for handler in logger.handlers:
            for old in [f for f in handler.filters if isinstance(f, ScrubFilter)]:
                handler.removeFilter(old)
            handler.addFilter(flt)
    return flt


async def require_internal_token(request: Request) -> None:
    """Fail closed: no configured token -> 503; missing/wrong header -> 401."""
    token = request.app.state.settings.internal_api_token
    if token is None:
        raise HTTPException(status_code=503, detail="service not configured")
    supplied = request.headers.get("x-internal-token", "")
    if not hmac.compare_digest(supplied.encode(), token.get_secret_value().encode()):
        raise HTTPException(status_code=401, detail="unauthorized")
