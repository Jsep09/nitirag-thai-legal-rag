"""Render README charts (light + dark SVGs) and a markdown table from a suite report.

uv run --group dev python -m eval.plot_suite eval/reports/suite-XXXX.json --out ../../docs/eval

Static images for GitHub, so every chart ships with the same numbers as a table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference categorical palette, slots 1-4 (validated on the adjacent pairlist in both modes;
# bars and lines only - never use 4 slots on a scatter).
THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e6e6e6",
        "series": ["#257de0", "#f47230", "#00b894", "#f2a600"],
    },
    "dark": {
        "surface": "#0d1117",  # GitHub dark canvas
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#30363d",
        "series": ["#338ced", "#e76624", "#00a888", "#d28e05"],
    },
}
MODE_LABEL = {
    "dense": "Dense",
    "bm25": "BM25 (PyThaiNLP)",
    "hybrid": "Hybrid (RRF)",
    "hybrid_rerank": "Hybrid + LLM rerank",
}


def _style(ax: plt.Axes, t: dict[str, Any]) -> None:
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], length=0, labelsize=10)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _fig(t: dict[str, Any], w: float = 8, h: float = 4.2) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(w, h), dpi=100)
    fig.patch.set_facecolor(t["surface"])
    _style(ax, t)
    return fig, ax


def _title(fig: plt.Figure, t: dict[str, Any], title: str, sub: str) -> None:
    fig.text(0.02, 0.96, title, fontsize=13, fontweight="bold", color=t["text"], va="top")
    fig.text(0.02, 0.89, sub, fontsize=9.5, color=t["muted"], va="top")


def quality_chart(rep: dict, t: dict[str, Any]) -> plt.Figure:
    metrics = [("hit@5", "Hit@5"), ("recall@5", "Recall@5"), ("mrr", "MRR"), ("ndcg@10", "nDCG@10")]
    runs = rep["retrieval"]
    fig, ax = _fig(t)
    width = 0.8 / len(runs)
    for i, run in enumerate(runs):
        xs = [j + (i - (len(runs) - 1) / 2) * width for j in range(len(metrics))]
        ax.bar(
            xs,
            [run["metrics"][k] for k, _ in metrics],
            width=width - 0.02,
            color=t["series"][i],
            label=MODE_LABEL.get(run["mode"], run["mode"]),
            edgecolor=t["surface"],
            linewidth=2,
        )
    ax.set_xticks(range(len(metrics)), [lbl for _, lbl in metrics])
    ax.set_ylim(0, 1)
    ax.legend(
        frameon=False,
        labelcolor=t["text"],
        ncol=len(runs),
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        fontsize=9.5,
        borderaxespad=0.2,
    )
    _title(
        fig,
        t,
        "Retrieval quality by mode",
        f"NitiBench-CCL, n={runs[0]['n']:,} questions vs gold sections (higher is better)",
    )
    fig.subplots_adjust(top=0.74, left=0.06, right=0.98, bottom=0.1)
    return fig


def recall_chart(rep: dict, t: dict[str, Any]) -> plt.Figure:
    ks = [1, 3, 5, 10]
    fig, ax = _fig(t)
    ends: list[tuple[float, str]] = []
    for i, run in enumerate(rep["retrieval"]):
        ys = [run["metrics"][f"recall@{k}"] for k in ks]
        ax.plot(
            ks,
            ys,
            color=t["series"][i],
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor=t["surface"],
            markeredgewidth=2,
        )
        ends.append((ys[-1], f"{MODE_LABEL.get(run['mode'], run['mode'])}  {ys[-1]:.2f}"))
    # Dodge end labels so close values don't overlap (min gap in data units).
    placed: list[float] = []
    for y, label in sorted(ends):
        y_lab = max(y, placed[-1] + 0.05) if placed else y
        placed.append(y_lab)
        ax.annotate(
            label,
            (ks[-1], y),
            xytext=(ks[-1] + 0.4, y_lab),
            textcoords="data",
            va="center",
            fontsize=9.5,
            color=t["text"],
        )
    ax.set_xticks(ks, [f"k={k}" for k in ks])
    ax.set_xlim(0.5, 14.5)
    ax.set_ylim(0, 1)
    _title(
        fig,
        t,
        "Recall@k",
        "Share of gold sections found in the top k results, averaged over questions",
    )
    fig.subplots_adjust(top=0.8, left=0.06, right=0.98, bottom=0.1)
    return fig


def latency_chart(rep: dict, t: dict[str, Any]) -> plt.Figure:
    runs = rep["retrieval"]
    fig, ax = _fig(t, h=3.2)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=t["grid"], linewidth=0.8)
    for i, run in enumerate(runs):
        p50, p95 = run["latency_ms"]["p50"], run["latency_ms"]["p95"]
        ax.plot([p50, p95], [i, i], color=t["grid"], linewidth=2, zorder=1)
        ax.scatter(
            [p50], [i], s=80, color=t["series"][i], zorder=2, edgecolors=t["surface"], linewidths=2
        )
        ax.scatter(
            [p95],
            [i],
            s=80,
            facecolors=t["surface"],
            edgecolors=t["series"][i],
            linewidths=2,
            zorder=2,
        )
        ax.annotate(
            f"p50 {p50:.0f} ms",
            (p50, i),
            xytext=(0, -16),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=t["muted"],
        )
        ax.annotate(
            f"p95 {p95:.0f} ms",
            (p95, i),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            color=t["muted"],
        )
    ax.set_yticks(range(len(runs)), [MODE_LABEL.get(r["mode"], r["mode"]) for r in runs])
    ax.set_ylim(len(runs) - 0.4, -0.7)  # first mode on top
    ax.set_xlim(left=0)
    ax.set_xlabel("ms per query (filled = p50, hollow = p95)", color=t["muted"], fontsize=9)
    _title(fig, t, "Retrieval latency", "Production deployment on Railway, 8 concurrent queries")
    fig.subplots_adjust(top=0.74, left=0.2, right=0.97, bottom=0.2)
    return fig


def e2e_chart(rep: dict, t: dict[str, Any]) -> plt.Figure:
    items = [
        ("citation_precision", "Citation precision"),
        ("citation_recall", "Citation recall"),
        ("citation_f1", "Citation F1"),
    ]
    runs = [x for x in (rep.get("e2e_baseline"), rep["e2e"]) if x]
    slot = {"dense": 0, "bm25": 1, "hybrid": 2, "hybrid_rerank": 3}
    fig, ax = _fig(t, h=3.4)
    width = 0.8 / len(runs)
    for i, e in enumerate(runs):
        xs = [j + (i - (len(runs) - 1) / 2) * width for j in range(len(items))]
        vals = [e["metrics"][k] for k, _ in items]
        ax.bar(
            xs,
            vals,
            width=width - 0.03,
            color=t["series"][slot.get(e["mode"], 0)],
            edgecolor=t["surface"],
            linewidth=2,
            label=MODE_LABEL.get(e["mode"], e["mode"]),
        )
        for x, v in zip(xs, vals, strict=True):
            ax.annotate(
                f"{v:.2f}",
                (x, v),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=t["text"],
            )
    ax.set_xticks(range(len(items)), [lbl for _, lbl in items])
    ax.set_ylim(0, 1.1)
    if len(runs) > 1:
        ax.legend(
            frameon=False,
            labelcolor=t["text"],
            ncol=len(runs),
            loc="lower left",
            bbox_to_anchor=(0, 1.0),
            fontsize=9.5,
            borderaxespad=0.2,
        )
    e = rep["e2e"]
    _title(
        fig,
        t,
        "End-to-end: are the cited sections the right ones?",
        f"{e['model']}, same random sample n={e['n']}, cited sections vs gold",
    )
    fig.subplots_adjust(top=0.7, left=0.06, right=0.98, bottom=0.12)
    return fig


def markdown_tables(rep: dict) -> str:
    head = "| Mode | Hit@1 | Hit@5 | Recall@5 | Recall@10 | MRR | nDCG@10 | p50 ms | p95 ms |\n"
    head += "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    rows = ""
    for r in rep["retrieval"]:
        m = r["metrics"]
        rows += (
            f"| {MODE_LABEL.get(r['mode'], r['mode'])} | {m['hit@1']:.3f} | {m['hit@5']:.3f} | "
            f"{m['recall@5']:.3f} | {m['recall@10']:.3f} | {m['mrr']:.3f} | "
            f"{m['ndcg@10']:.3f} | {r['latency_ms']['p50']:.0f} | {r['latency_ms']['p95']:.0f} |\n"
        )
    out = head + rows
    runs = [x for x in (rep.get("e2e_baseline"), rep.get("e2e")) if x]
    if runs:
        out += (
            f"\n| End-to-end (n={runs[-1]['n']}, same sample) | Citation P | Citation R | "
            "Citation F1 | Answerable | Dropped citations | p50 s | p95 s | Cost / query |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        )
        for e in runs:
            m = e["metrics"]
            out += (
                f"| {MODE_LABEL.get(e['mode'], e['mode'])} + {e['model']} | "
                f"{m['citation_precision']:.3f} | {m['citation_recall']:.3f} | "
                f"{m['citation_f1']:.3f} | {m['answerable_rate']:.0%} | "
                f"{m['dropped_citation_rate']:.0%} | {e['latency_ms']['p50'] / 1000:.1f} | "
                f"{e['latency_ms']['p95'] / 1000:.1f} | ${e['cost_usd_per_query']:.4f} |\n"
            )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/eval"))
    args = ap.parse_args(argv)
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    charts = {
        "retrieval-quality": quality_chart,
        "recall-at-k": recall_chart,
        "latency": latency_chart,
    }
    if rep.get("e2e"):
        charts["e2e-citations"] = e2e_chart
    plt.rcParams["svg.fonttype"] = "none"
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    for name, fn in charts.items():
        for theme, t in THEMES.items():
            fig = fn(rep, t)
            fig.savefig(args.out / f"{name}-{theme}.svg", facecolor=t["surface"])
            plt.close(fig)
    (args.out / "results.md").write_text(markdown_tables(rep), encoding="utf-8")
    (args.out / "suite.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"wrote {len(charts) * 2} charts + results.md to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
