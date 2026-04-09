"""Local replacements for ``vertexai.preview.evaluation.notebook_utils``.

The Vertex AI evaluation SDK ships a small ``notebook_utils`` module with
visualization helpers used by the official RAG-evaluation Codelab. The exact
import path has shifted between SDK versions, so to keep the workshop stable
we re-implement the four helpers used by the Codelab here:

* ``display_eval_result(title, eval_result)``
* ``display_radar_plot(eval_results, metrics)``
* ``display_bar_plot(eval_results, metrics)``
* ``display_explanations(eval_result, num=None, metrics=None)``

These functions accept the same ``EvalResult`` objects returned by
``vertexai.evaluation.EvalTask.evaluate()`` (which expose ``summary_metrics``
and ``metrics_table`` attributes).
"""

from __future__ import annotations

from math import pi
from typing import Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _summary_df(eval_result) -> pd.DataFrame:
    summary = getattr(eval_result, "summary_metrics", None) or {}
    return pd.DataFrame.from_dict(summary, orient="index", columns=["value"])


def _metrics_table(eval_result) -> pd.DataFrame:
    table = getattr(eval_result, "metrics_table", None)
    if table is None:
        return pd.DataFrame()
    return table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)


def _mean_score(eval_result, metric: str) -> float:
    """Best-effort lookup of the aggregate score for ``metric``."""
    summary = getattr(eval_result, "summary_metrics", None) or {}
    for key in (f"{metric}/mean", f"{metric}_mean", metric):
        if key in summary:
            try:
                return float(summary[key])
            except (TypeError, ValueError):
                continue
    table = _metrics_table(eval_result)
    for col in (f"{metric}/score", f"{metric}_score", metric):
        if col in table.columns:
            return float(pd.to_numeric(table[col], errors="coerce").mean())
    return float("nan")


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def display_eval_result(title: str, eval_result) -> None:
    """Render the summary metrics and per-row table for one EvalResult."""
    display(Markdown(f"### {title}"))
    display(Markdown("**Summary metrics**"))
    display(_summary_df(eval_result))
    display(Markdown("**Row-level metrics**"))
    display(_metrics_table(eval_result))


def display_radar_plot(
    eval_results: Sequence[Tuple[str, object]],
    metrics: Iterable[str],
) -> None:
    """Plot a radar (spider) chart comparing multiple eval results."""
    metrics = list(metrics)
    n = len(metrics)
    angles = [i / float(n) * 2 * pi for i in range(n)] + [0.0]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    plt.xticks(angles[:-1], metrics, size=9)
    ax.set_rlabel_position(0)
    ax.set_ylim(0, 5)

    for label, result in eval_results:
        values = [_mean_score(result, m) for m in metrics]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=label)
        ax.fill(angles, values, alpha=0.15)

    plt.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    plt.title("Evaluation comparison", y=1.08)
    plt.tight_layout()
    plt.show()


def display_bar_plot(
    eval_results: Sequence[Tuple[str, object]],
    metrics: Iterable[str],
) -> None:
    """Plot a grouped bar chart comparing multiple eval results."""
    metrics = list(metrics)
    labels = [label for label, _ in eval_results]
    data = np.array(
        [[_mean_score(r, m) for m in metrics] for _, r in eval_results]
    )

    x = np.arange(len(metrics))
    width = 0.8 / max(len(labels), 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, label in enumerate(labels):
        ax.bar(x + i * width, data[i], width, label=label)

    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels(metrics, rotation=30, ha="right")
    ax.set_ylabel("Mean score")
    ax.set_title("Evaluation comparison")
    ax.legend()
    plt.tight_layout()
    plt.show()


def display_explanations(
    eval_result,
    num: Optional[int] = None,
    metrics: Optional[List[str]] = None,
) -> None:
    """Pretty-print the per-row explanation columns from an EvalResult."""
    table = _metrics_table(eval_result)
    if table.empty:
        display(Markdown("_No metrics_table available on this result._"))
        return

    explanation_cols = [c for c in table.columns if c.endswith("/explanation")]
    if metrics:
        explanation_cols = [
            c for c in explanation_cols
            if any(c.startswith(f"{m}/") for m in metrics)
        ]

    rows = table.head(num) if num else table
    for idx, row in rows.iterrows():
        display(Markdown(f"---\n#### Row {idx}"))
        if "prompt" in row:
            display(Markdown(f"**Prompt:** {row['prompt']}"))
        if "response" in row:
            display(Markdown(f"**Response:** {row['response']}"))
        for col in explanation_cols:
            metric_name = col.replace("/explanation", "")
            score_col = f"{metric_name}/score"
            score = row.get(score_col, "—")
            display(Markdown(f"**{metric_name}** — score: `{score}`"))
            display(Markdown(f"> {row[col]}"))
