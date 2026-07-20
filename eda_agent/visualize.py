"""Chart generation for the EDA report.

Utilitarian, auto-generated diagnostic plots (matplotlib, headless Agg backend):
missingness, correlation heatmap, numeric distributions, top categorical levels,
and a target chart. Each is optional and skipped gracefully when not applicable.
Returns lightweight descriptors the report module embeds.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # no display; write files only
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import _numeric_frame  # reuse the same numeric-frame logic
from .config import Settings  # noqa: E402
from .schemas import AnalysisResult  # noqa: E402

# Colorblind-safe accents (Okabe-Ito subset).
_BLUE = "#0072B2"
_ORANGE = "#E69F00"
_RED = "#D55E00"


class Chart:
    def __init__(self, title: str, rel_path: str, caption: str = ""):
        self.title = title
        self.rel_path = rel_path
        self.caption = caption


def _style():
    plt.rcParams.update({
        "figure.autolayout": True,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    })


def generate_charts(
    df: pd.DataFrame, analysis: AnalysisResult, settings: Settings, output_dir: Path
) -> list[Chart]:
    if not settings.make_charts:
        return []
    _style()
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    charts: list[Chart] = []

    for maker in (_missingness_chart, _correlation_heatmap,
                  _numeric_distributions, _categorical_bars):
        try:
            c = maker(df, analysis, settings, charts_dir)
            if c:
                charts.append(c)
        except Exception:  # a broken chart must never break the report
            plt.close("all")

    try:
        tc = _target_chart(df, analysis, settings, charts_dir)
        if tc:
            charts.append(tc)
    except Exception:
        plt.close("all")

    return charts


# --------------------------------------------------------------------------- #
def _missingness_chart(df, analysis, settings, charts_dir) -> Optional[Chart]:
    miss = [(c.name, c.null_rate) for c in analysis.profile.columns if c.null_rate > 0]
    if not miss:
        return None
    miss.sort(key=lambda x: x[1], reverse=True)
    miss = miss[:30]
    names = [m[0] for m in miss][::-1]
    rates = [m[1] * 100 for m in miss][::-1]

    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.32 * len(names) + 1)), dpi=settings.chart_dpi)
    ax.barh(names, rates, color=_BLUE)
    ax.set_xlabel("Missing (%)")
    ax.set_title("Missingness by column")
    ax.set_xlim(0, max(100, max(rates) * 1.1))
    path = charts_dir / "missingness.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Chart("Missingness by column", f"charts/{path.name}",
                 "Share of null values per column (columns with any missing values).")


def _correlation_heatmap(df, analysis, settings, charts_dir) -> Optional[Chart]:
    num = _numeric_frame(df, analysis.profile)
    if num.shape[1] < 2:
        return None
    if num.shape[1] > 40:  # keep it legible
        num = num.iloc[:, :40]
    corr = num.corr(method="pearson", numeric_only=True)
    n = corr.shape[0]
    fig, ax = plt.subplots(figsize=(min(1 + 0.5 * n, 14), min(1 + 0.5 * n, 14)),
                           dpi=settings.chart_dpi)
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n)); ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(n)); ax.set_yticklabels(corr.index)
    ax.set_title("Pearson correlation")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if n <= 15:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center",
                        fontsize=6, color="black")
    path = charts_dir / "correlation_heatmap.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Chart("Correlation heatmap", f"charts/{path.name}",
                 "Pearson correlation among numeric columns.")


def _numeric_distributions(df, analysis, settings, charts_dir) -> Optional[Chart]:
    # pick the most "interesting" numeric columns: highest |skew| first
    numeric_cols = [(c.name, abs(c.numeric.skew or 0))
                    for c in analysis.profile.columns
                    if c.numeric is not None and c.semantic_type in
                    ("numeric_continuous", "numeric_discrete")]
    if not numeric_cols:
        return None
    numeric_cols.sort(key=lambda x: x[1], reverse=True)
    cols = [c[0] for c in numeric_cols[:settings.max_dist_charts]]

    ncols = min(3, len(cols))
    nrows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.6 * nrows),
                             dpi=settings.chart_dpi, squeeze=False)
    for idx, col in enumerate(cols):
        ax = axes[idx // ncols][idx % ncols]
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        ax.hist(vals, bins=40, color=_BLUE, alpha=0.85)
        ax.set_title(col, fontsize=9)
    for j in range(len(cols), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle("Numeric distributions (most skewed first)", y=1.0)
    path = charts_dir / "numeric_distributions.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Chart("Numeric distributions", f"charts/{path.name}",
                 "Histograms of numeric columns, ordered by skewness.")


def _categorical_bars(df, analysis, settings, charts_dir) -> Optional[Chart]:
    cat_cols = [c.name for c in analysis.profile.columns
                if c.semantic_type in ("categorical", "boolean")
                and c.categorical is not None and c.n_unique <= 30]
    cat_cols = cat_cols[:6]
    if not cat_cols:
        return None
    ncols = min(3, len(cat_cols))
    nrows = math.ceil(len(cat_cols) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.8 * nrows),
                             dpi=settings.chart_dpi, squeeze=False)
    for idx, col in enumerate(cat_cols):
        ax = axes[idx // ncols][idx % ncols]
        vc = df[col].astype(str).value_counts().head(10)[::-1]
        ax.barh(vc.index, vc.values, color=_ORANGE)
        ax.set_title(col, fontsize=9)
    for j in range(len(cat_cols), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.suptitle("Top categorical levels", y=1.0)
    path = charts_dir / "categorical_top.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Chart("Top categorical levels", f"charts/{path.name}",
                 "Most frequent levels for low-cardinality categorical columns.")


def _target_chart(df, analysis, settings, charts_dir) -> Optional[Chart]:
    ta = analysis.target_analysis
    if ta is None:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=settings.chart_dpi)
    if ta.task_type == "classification" and ta.class_distribution:
        items = sorted(ta.class_distribution.items(), key=lambda kv: kv[1], reverse=True)
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        ax.bar(range(len(labels)), vals, color=_RED)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("count")
        ax.set_title(f"Target class distribution: {ta.target}")
    elif ta.task_type == "regression":
        vals = pd.to_numeric(df[ta.target], errors="coerce").dropna()
        ax.hist(vals, bins=40, color=_RED, alpha=0.85)
        ax.set_title(f"Target distribution: {ta.target}")
    else:
        plt.close(fig)
        return None
    path = charts_dir / "target.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Chart("Target", f"charts/{path.name}",
                 f"Distribution of the target column '{ta.target}'.")
