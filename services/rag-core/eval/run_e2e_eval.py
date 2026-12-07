"""End-to-end answer evaluation (stub).

TODO: for each NitiBench CCL example, call generation (rag_core.generation.chain.generate),
then score with Ragas (optional dependency group `eval`: `uv sync --group eval`):
faithfulness, answer relevancy, plus citation precision/recall/F1 from eval.metrics.citation_prf.
Requires OPENAI_API_KEY (judge model) and a populated database; deliberately not run in CI.
"""

from __future__ import annotations


def main() -> int:
    try:
        import ragas  # noqa: F401
    except ImportError:
        print("ragas not installed. Run: uv sync --group eval")
        return 2
    raise NotImplementedError(
        "TODO: wire Ragas faithfulness over generated answers (see module docstring)"
    )


if __name__ == "__main__":
    raise SystemExit(main())
