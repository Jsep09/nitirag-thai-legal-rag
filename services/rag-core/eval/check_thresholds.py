"""Exit non-zero if a report's metrics fall below eval/thresholds.json.

uv run python -m eval.check_thresholds eval/reports/<report>.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

THRESHOLDS = Path(__file__).parent / "thresholds.json"


def check(metrics: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    failures = []
    for name, minimum in thresholds.items():
        if name not in metrics:
            failures.append(f"{name}: missing from report")
        elif metrics[name] < minimum:
            failures.append(f"{name}: {metrics[name]:.4f} < {minimum:.4f}")
    return failures


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__)
        return 2
    report = json.loads(Path(args[0]).read_text())
    failures = check(report["metrics"], json.loads(THRESHOLDS.read_text()))
    for f in failures:
        print("FAIL", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
